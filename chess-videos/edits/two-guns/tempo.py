"""The beat of the song: beat k = PHASE + k * BEAT seconds into the song.  The film is beats B_IN to B_END."""
FPS, BEAT, PHASE = 30, .65270, 0.0                      # 91.9 bpm
B_IN, B_END = 76, 161.5                                 # the last hit is on 160, then the song rings out


def T(b):
    """beat of the song -> second of the film"""
    return (b - B_IN) * BEAT
