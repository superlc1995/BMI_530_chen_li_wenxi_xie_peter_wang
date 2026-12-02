"""Run fine-tuning in a separate Python process to survive Streamlit reruns.

Can be executed with the same conda interpreter as the GUI. Checkpoints and status
remain under an app-controlled job folder. No test data is ever used for training.
"""
import argparse
import json
import os
import traceback
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from app_services import device_for_run, load_model, evaluate_checkpoint
from dataset import PatchDataset
from labels import CLASS_NAMES, NUM_CLASSES, IGNORE_INDEX


# Persist progress to a JSON file that the Streamlit GUI can poll.
def write_status(job_dir, **kwargs):
    path = Path(job_dir)/'status.json'
    content = {}
    if path.exists():
        try: content=json.loads(path.read_text())
        except (ValueError, OSError): content={}
    content.update(kwargs)
    # Atomic replacement prevents the GUI reading a half-written status file.
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(content, indent=2))
    os.replace(str(tmp), str(path))


# Fine-tune an existing checkpoint on uploaded train data in a separate process.
def run(job_dir, data_root, initial_checkpoint, train_split='train', val_root=None,
        val_split='val', epochs=1, batch_size=2, lr=1e-5, cpu=False):
    # Every fine-tuning run gets its own folder for logs and checkpoints.
    job_dir=Path(job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)
    if epochs < 1 or epochs > 50 or batch_size < 1 or batch_size > 16 or lr <= 0:
        raise ValueError('Invalid training configuration')
    torch.manual_seed(42)
    device = device_for_run(cpu)
    # Resume from the chosen local checkpoint rather than initializing a new model.
    model=load_model(initial_checkpoint, device)
    # Only the designated train split contributes gradients.
    train_ds=PatchDataset(data_root,train_split)
    loader=DataLoader(train_ds,batch_size=batch_size,shuffle=True,num_workers=0)
    # Validation is optional, and must remain independent from training.
    val_available=val_root is not None
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
    loss_fn=torch.nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    # Expose training state, current epoch, and expected batch count to the UI.
    write_status(job_dir,state='running',epoch=0,step=0,total_steps=epochs*len(loader),
                 train_count=len(train_ds),device=str(device))
    best_dice = -1.0
    # The live classroom demo typically uses one epoch.
    for epoch in range(1,epochs+1):
        model.train()
        total_loss=0.0
        for step,(images,target) in enumerate(loader,1):
            images,target=images.to(device),target.to(device)
            # Standard gradient step: zero, forward, calculate loss, backward, update.
            optimizer.zero_grad()
            logits=model(images)
            loss=loss_fn(logits,target)
            # Stop early if training becomes numerically unstable.
            if not torch.isfinite(loss).item():
                raise RuntimeError('Non-finite training loss; check labels')
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu())
            # Publish progress periodically without writing JSON on every batch.
            if step==1 or step%5==0 or step==len(loader):
                # Expose training state, current epoch, and expected batch count to the UI.
                write_status(job_dir,state='running', epoch=epoch, step=(epoch-1)*len(loader)+step,
                             total_steps=epochs*len(loader),train_loss=round(total_loss/step,6))
                print('Epoch {}/{}, batch {}/{}, mean loss {:.5f}'.format(epoch,epochs,step,len(loader),total_loss/step),flush=True)
        # Always save latest checkpoint; optional validation only used for selection.
        # Save weights plus metadata needed to verify class and architecture compatibility.
        checkpoint={'model':model.state_dict(),'class_names':CLASS_NAMES,
                    'architecture':'ResNet18UNet','epoch':epoch,
                    'train_split':train_split,'source_checkpoint':str(initial_checkpoint)}
        # Always provide the last-epoch checkpoint even without validation data.
        torch.save(checkpoint, str(job_dir/'last.pt'))
        details={'train_loss':round(total_loss/max(1,len(loader)),6)}
        # If supplied, validation selects best.pt; held-out test images are never used here.
        if val_available:
            scores=evaluate_checkpoint(model,val_root,val_split,device,batch_size=batch_size)
            details['validation']=scores
            metric=scores.get('mean_dice')
            if metric is not None and metric>best_dice:
                best_dice=metric
                checkpoint['val']=scores
                torch.save(checkpoint, str(job_dir/'best.pt'))
        # Expose training state, current epoch, and expected batch count to the UI.
        write_status(job_dir,state='running',epoch=epoch,**details)
    # Expose training state, current epoch, and expected batch count to the UI.
    # Mark completion so the GUI can list the new checkpoint.
    write_status(job_dir,state='completed',epoch=epochs,step=epochs*len(loader),
                 total_steps=epochs*len(loader),checkpoint='last.pt',best_checkpoint=('best.pt' if best_dice>=0 else None))
    print('Training completed:',job_dir/'last.pt',flush=True)


# Parse arguments passed by the Streamlit job launcher.
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--job-dir',type=Path,required=True)
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--train-split',default='train')
    p.add_argument('--val-root',type=Path)
    p.add_argument('--val-split',default='val')
    p.add_argument('--epochs',type=int,default=1)
    p.add_argument('--batch-size',type=int,default=2)
    p.add_argument('--lr',type=float,default=1e-5)
    p.add_argument('--cpu',action='store_true')
    a=p.parse_args()
    try:
        run(a.job_dir,a.data_root,a.checkpoint,train_split=a.train_split,val_root=a.val_root,
            val_split=a.val_split,epochs=a.epochs,batch_size=a.batch_size,lr=a.lr,cpu=a.cpu)
    except Exception as exc:
        write_status(a.job_dir,state='failed',error=str(exc),traceback=traceback.format_exc())
        traceback.print_exc()
        raise SystemExit(1)

if __name__=='__main__': main()
