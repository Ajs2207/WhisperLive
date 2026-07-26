from .faster_whisper_asr import FasterWhisperASR
from .whisper_asr import WhisperASR


class ASRFactory:
    @staticmethod
    def create_asr_pipeline(asr_type, **kwargs):
        if asr_type == "whisper":
            print("Creating WhisperASR pipeline")
            return WhisperASR(**kwargs)
        if asr_type == "faster_whisper":
            print("Creating FasterWhisperASR pipeline")
            return FasterWhisperASR(**kwargs)
        else:
            raise ValueError(f"Unknown ASR pipeline type: {asr_type}")
