"""Deterministic uniform-like per-image caption selection independent of workers."""
import hashlib

def caption_index(seed, epoch, image_id, count):
    if count < 1:raise ValueError('Image needs a caption')
    key=f'{seed}:{epoch}:{image_id}'.encode('ascii')
    return int.from_bytes(hashlib.blake2b(key,digest_size=8).digest(),'little') % count
