"""Conservative known-buffer RAM budget; not a prediction of game RSS or VRAM."""
from .frame_buffer import FRAME_BYTES, HISTORY, SHAPE
from math import prod


def estimate_memory(slots, config, model, replay_frames=32):
    frame_bytes = prod(getattr(model, "observation_shape", SHAPE)[1:])
    transitions = slots * config.horizon
    recurrent = bool(getattr(model, "recurrent", False))
    # A continuous episode needs one initial frame per slot plus one per
    # transition. Short truncated episodes can need two distinct frames each.
    ordinary_frames = transitions + slots*(1 if recurrent else HISTORY)
    worst_frames = transitions*(2 if recurrent else HISTORY+1)
    fifo = slots*(HISTORY+1)*frame_bytes
    # Retain the legacy estimate for old game binaries, and account for
    # compressed modern rings plus parallel raw receive/compression scratch.
    replay = 0
    if replay_frames:
        extra = max(1280*720*3, frame_bytes) + 65536
        replay = max(slots*replay_frames*frame_bytes,
                     min(64*1024**2, slots*replay_frames*extra)) + slots*extra*2
    hidden = bank = worst_bank = 0
    net = getattr(model, "model", None)
    gru = getattr(getattr(net, "temporal", None), "gru", None)
    if recurrent and gru is not None:
        hidden = transitions*2*gru.num_layers*gru.hidden_size*4
    memory = getattr(net, "memory_bank", None)
    if memory is not None:
        size = memory.slots*(2*memory.dimension+1)*4
        segment = min(config.sequence_length,config.minibatch)
        bank = slots*((config.horizon+segment-1)//segment+2)*size
        worst_bank = transitions*2*size
    # Host staging arrays, optimizer metadata and allocator overhead are
    # not precisely predictable. Allow two full microbatch/segment buffers.
    width = min(config.sequence_length,config.minibatch) if recurrent else config.microbatch*HISTORY
    staging = 2*width*frame_bytes
    base = fifo+replay+hidden+staging+getattr(model, "success_bytes", 0)
    # Lower bound for RGB staging only; activation/parameter/optimizer memory is additional.
    gpu_input=4*frame_bytes*config.microbatch*(1 if recurrent else HISTORY)
    return dict(transitions=transitions, gpu_input_bytes=gpu_input, typical_bytes=base+ordinary_frames*frame_bytes+bank,
                upper_buffer_bytes=base+worst_frames*frame_bytes+worst_bank,
                rollout_bytes=ordinary_frames*frame_bytes, fifo_bytes=fifo,
                replay_bytes=replay, hidden_bytes=hidden, bank_bytes=bank,
                staging_bytes=staging)


def check_memory(budget, reserve_mib=512):
    """Fail before launch if even normal full rollout would exhaust RAM."""
    try:
        import psutil
    except ImportError:
        return dict(budget,available_bytes=None,reserve_bytes=reserve_mib*1048576)
    available = int(psutil.virtual_memory().available)
    reserve = reserve_mib*1048576
    result = dict(budget,available_bytes=available,reserve_bytes=reserve)
    if budget["typical_bytes"]+reserve > available:
        raise MemoryError("Прогноз буферов PPO: %.0f МиБ, доступно %.0f МиБ, резерв %.0f МиБ. Уменьшите horizon/число игр." %
                          (budget["typical_bytes"]/1048576,available/1048576,reserve/1048576))
    return result
