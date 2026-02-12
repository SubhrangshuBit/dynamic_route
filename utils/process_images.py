import os
from argparse import ArgumentParser
from subprocess import call
from joblib import Parallel, delayed
parser = ArgumentParser()

def dicom2nifti(args, folder: str):
    os.makedirs(os.path.join(args.target, folder), exist_ok=True)
    #arguments documentation: https://manpages.ubuntu.com/manpages/lunar/man1/dcm2niix.1.html
    call(f"dcm2niix -o {os.path.join(args.target, folder)} -z y -f %p_%s {os.path.join(sourcedir, folder)}", shell=True)
    print("Processing done for: ", folder)

def main(args):
    #check for patient directories
    folders = os.listdir(args.source)
    assert len(folders) > 0, "No folder found"
    #loop over directories
    Parallel(n_jobs=16, verbose=50)(delayed(dicom2nifti)(args, folder) for folder in folders)
        
    return 0

if __name__ == "__main__":
    sourcedir = "/projectnb/vkolagrp/datasets/BMC_1000/images/sourcedata/"
    targetdir = "./raw/"

    parser.add_argument("-source", type=str, default=sourcedir, help="Source directory of participant DICOM files")
    parser.add_argument("-target", type=str, default=targetdir, help="Target directory of participant NIFTI files")
    args = parser.parse_args()

    main(args)