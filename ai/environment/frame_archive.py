"""NPZ with temporal XOR deltas; exact RGB recovery and bounded scratch space."""
import zipfile
import numpy as np


def write_delta_npz(stream, frames, **arrays):
    if not frames:
        raise ValueError("Empty frame archive")
    shape = frames[0].shape
    if len(shape)!=3 or shape[0]!=3:
        raise ValueError("Invalid RGB frame")
    scratch = np.empty(shape,np.uint8)
    previous = None
    with zipfile.ZipFile(stream,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        with z.open("frames.npy","w",force_zip64=True) as out:
            np.lib.format.write_array_header_1_0(out,dict(
                descr=np.lib.format.dtype_to_descr(np.dtype(np.uint8)),
                fortran_order=False,shape=(len(frames),)+shape))
            for frame in frames:
                if frame.shape!=shape or frame.dtype!=np.uint8:
                    raise ValueError("Inconsistent RGB frame")
                frame=np.ascontiguousarray(frame)
                if previous is None:
                    out.write(memoryview(frame).cast("B"))
                else:
                    np.bitwise_xor(frame,previous,out=scratch)
                    out.write(memoryview(scratch).cast("B"))
                previous=frame
        for key,array in arrays.items():
            with z.open(key+".npy","w",force_zip64=True) as out:
                np.lib.format.write_array(out,np.asarray(array),allow_pickle=False)


def decode_delta_frames(frames):
    """Call only after bounded NPY header validation; decode in place."""
    for i in range(1,len(frames)):
        np.bitwise_xor(frames[i],frames[i-1],out=frames[i])
    return frames
