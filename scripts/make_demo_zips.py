"""Package already prepared BCSS splits into browser-uploadable ZIPs.

Run from project root:
    python scripts/make_demo_zips.py --data data/bcss_demo --out demo_uploads
"""
import argparse
import zipfile
from pathlib import Path


# Create a ZIP with paired images/masks from a prepared BCSS partition.
def package_split(data_root, split, out_dir):
    root=Path(data_root)/split
    # The ZIP contains every PNG found in the named split.
    images=sorted((root/'images').glob('*.png'))
    if not images:
        raise FileNotFoundError('Missing PNG images in {}'.format(root/'images'))
    if not (root/'masks').exists():
        raise FileNotFoundError('Missing masks in {}'.format(root/'masks'))
    out_dir=Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dest=out_dir/(split+'.zip')
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for img in images:
            mask=root/'masks'/img.name
            if not mask.exists():
                raise FileNotFoundError(str(mask))
            # Keep images/ and masks/ directory names because the GUI upload validator expects them.
            z.write(img,'images/'+img.name)
            z.write(mask,'masks/'+mask.name)
    print('{}: {} image/mask pairs -> {}'.format(split,len(images),dest))


# By default, build train.zip, val.zip, and test.zip for GUI testing.
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=Path('data/bcss_demo'))
    parser.add_argument('--out',type=Path,default=Path('demo_uploads'))
    parser.add_argument('--splits',nargs='+',default=['train','val','test'])
    args=parser.parse_args()
    for s in args.splits: package_split(args.data,s,args.out)


if __name__=='__main__': main()
