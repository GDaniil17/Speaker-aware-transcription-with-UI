"""Private JSON-lines worker launched with the isolated Transformers interpreter."""

import json
import sys
from contextlib import redirect_stdout


def load(kind, folder, device):
    import torch
    from transformers import (
        AutoModelForAudioFrameClassification,
        AutoModelForSpeechSeq2Seq,
        AutoProcessor,
        VoxtralRealtimeForConditionalGeneration,
    )

    cls = {
        "nemotron": AutoModelForAudioFrameClassification,
        "canary": AutoModelForSpeechSeq2Seq,
        "voxtral": VoxtralRealtimeForConditionalGeneration,
    }[kind]
    processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
    dtype = torch.float32
    if kind == "voxtral" and device != "cpu":
        dtype = (
            torch.float16
            if device.startswith("cuda") and not torch.cuda.is_bf16_supported()
            else torch.bfloat16
        )
    model = cls.from_pretrained(folder, local_files_only=True, dtype=dtype).eval().to(device)
    return processor, model


def infer(kind, processor, model, request):
    import soundfile as sf
    import torch

    with sf.SoundFile(request["path"]) as stream:
        if stream.samplerate != 16000 or stream.channels != 1:
            raise ValueError("Expected 16 kHz mono audio")
        stream.seek(round(request.get("start", 0) * 16000))
        audio = stream.read(request.get("frames", -1), dtype="float32")
    with torch.inference_mode():
        if kind == "nemotron":
            inputs = processor(audio, sampling_rate=16000).to(model.device, dtype=model.dtype)
            logits = model(**inputs).logits
            return processor.extract_speaker_dict(logits, inputs.attention_mask)[0]
        if kind == "canary":
            inputs = processor.apply_transcription_request(
                audio=audio,
                source_language=request["language"],
                target_language=request.get("target"),
            ).to(model.device)
            tokens = model.generate(**inputs, max_new_tokens=256)
            return processor.decode(tokens, skip_special_tokens=True)[0].strip()
        inputs = processor(audio, return_tensors="pt").to(model.device, dtype=model.dtype)
        tokens = model.generate(**inputs)
        return processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()


def serve(kind, folder, device):
    channel = sys.stdout
    with redirect_stdout(sys.stderr):
        loaded = None
        for line in sys.stdin:
            try:
                if loaded is None:
                    loaded = load(kind, folder, device)
                reply = {"result": infer(kind, *loaded, json.loads(line))}
            except Exception as exc:
                reply = {"error": f"{type(exc).__name__}: {exc}"}
            print(json.dumps(reply), file=channel, flush=True)


if __name__ == "__main__":
    serve(*sys.argv[1:])
