"""Checks for optional integration inputs. Corrupt or partial inputs still fail."""
import os
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path(os.environ.get('COURSE_DEPTH_ARCHIVE', ROOT.parent / 'downloads/buaa_image_segmentation/blender.zip'))
needs_archive = unittest.skipUnless(ARCHIVE.is_file(), 'Set COURSE_DEPTH_ARCHIVE to the course ZIP')


def needs_checkpoint(size):
    folder = ROOT / f'pretrained/mask2former_swin_{size}_coco_instance'
    supplied = folder.is_dir() and any(folder.iterdir())
    return unittest.skipUnless(supplied, f'Optional Swin-{size} COCO initialization unavailable')


def needs_experiment(path):
    return unittest.skipUnless((ROOT / 'reports' / path).is_file(), f'Optional experiment file: reports/{path}')
