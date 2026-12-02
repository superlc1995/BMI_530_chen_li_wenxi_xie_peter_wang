"""Train a five-class ResNet18 U-Net baseline and optionally fine-tune a checkpoint."""
import argparse
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from dataset import PatchDataset
from labels import IGNORE_INDEX, NUM_CLASSES, CLASS_NAMES
from metrics import compute_metrics, update_confusion
from model import ResNet18UNet


# Compute validation/test Dice and IoU without modifying model weights.
def evaluate(model, loader, device):
    model.eval()
    confusion = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.int64)
    with torch.no_grad():
        for images, target in loader:
            images = images.to(device)
            target = target.to(device)
            logits = model(images)
            update_confusion(confusion, logits.argmax(1), target)
    return compute_metrics(confusion)


# Command-line baseline training; the GUI uses train_worker.py instead.
def run(args):
    # Seed torch randomness for more repeatable classroom experiments.
    torch.manual_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    # The selected train or init split is the only split used for gradient updates.
    train_loader = DataLoader(PatchDataset(args.data, args.train_split), batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers)
    # Validation determines the best checkpoint; it does not update the model.
    val_loader = DataLoader(PatchDataset(args.data, 'val'), batch_size=args.batch_size,
                            num_workers=args.num_workers)
    test_loader = None
    # Keep held-out test data out of model selection when --skip-test is given.
    if not args.skip_test:
        test_loader = DataLoader(PatchDataset(args.data, 'test'), batch_size=args.batch_size,
                                 num_workers=args.num_workers)
    # Fresh start: optional ImageNet encoder weights; resume: load an existing checkpoint.
    model = ResNet18UNet(NUM_CLASSES, imagenet_pretrained=args.pretrained and not args.resume).to(device)
    # Fine-tuning restores model weights, but starts a new optimizer.
    if args.resume:
        chk = torch.load(args.resume, map_location='cpu')
        if chk.get('class_names') != CLASS_NAMES:
            raise ValueError('Checkpoint class names differ from this project')
        if chk.get('architecture') not in (None, 'ResNet18UNet'):
            raise ValueError('Incompatible checkpoint architecture; expected ResNet18UNet')
        model.load_state_dict(chk['model'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    # The ignore ID (255) excludes unlabeled pixels from the loss.
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    args.output.mkdir(parents=True, exist_ok=True)
    best_dice = -1.0
    best_path = args.output / 'best.pt'
    # Each epoch iterates over the selected training images once.
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, total_steps = 0., 0
        for step, (images, labels) in enumerate(train_loader, start=1):
            images, labels = images.to(device), labels.to(device)
            # Typical update: clear gradients -> forward -> loss -> backward -> step.
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            total_steps += 1
            if args.log_every and step % args.log_every == 0:
                print(f'epoch={epoch}/{args.epochs} step={step}/{len(train_loader)} '
                      f'train_loss={total_loss/total_steps:.4f}', flush=True)
        # Evaluate only after the epoch; this does not perform backpropagation.
        val = evaluate(model, val_loader, device)
        print(f'epoch={epoch}/{args.epochs} train_loss={total_loss/max(total_steps,1):.4f} '
              f'val_mean_dice={val["mean_dice"]:.4f} val_mean_iou={val["mean_iou"]:.4f}', flush=True)
        # Keep the checkpoint with the highest validation mean Dice.
        if val['mean_dice'] is not None and val['mean_dice'] > best_dice:
            best_dice = val['mean_dice']
            torch.save({'model':model.state_dict(), 'class_names':CLASS_NAMES,
                        'epoch':epoch, 'val':val,
                        'architecture':'ResNet18UNet',
                        'train_split':args.train_split,
                        'source_checkpoint':str(args.resume) if args.resume else None}, best_path)
            (args.output / 'best_validation.json').write_text(json.dumps(val, indent=2))
    if best_dice < 0:
        raise RuntimeError('No validation scores; check valid labels in data')
    # Optional final held-out evaluation uses the best validation checkpoint.
    if test_loader is not None:
        model.load_state_dict(torch.load(best_path, map_location='cpu')['model'])
        test = evaluate(model, test_loader, device)
        (args.output / 'test_metrics.json').write_text(json.dumps(test, indent=2))
        print('Held-out test metrics:', json.dumps(test, indent=2))
    print('Best checkpoint:', best_path)


# Parse reproducible command-line settings for offline experiments.
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=Path('data/bcss'))
    p.add_argument('--train-split', choices=['train', 'init'], default='train')
    p.add_argument('--skip-test', action='store_true',
                   help='Keep test labels untouched until final before/after comparison')
    p.add_argument('--log-every', type=int, default=5,
                   help='Print step-level progress every N batches (0 disables)')
    p.add_argument('--output', type=Path, default=Path('runs/baseline'))
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--num-workers', type=int, default=2)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--pretrained', action='store_true', help='Download ImageNet encoder weights')
    p.add_argument('--resume', type=Path, default=None, help='Fine-tune weights from existing model checkpoint')
    p.add_argument('--cpu', action='store_true')
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        p.error('Need epochs>=1 and batch-size>=1')
    run(args)

if __name__ == '__main__':
    main()
