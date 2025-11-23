# Quick Start Guide - ASR Transcriber v2.0

Get up and running with ASR Transcriber in 5 minutes.

## Installation (1 minute)

```bash
cd asr-transcriber
pip install -e .
```

This installs:
- faster-whisper (ASR engine)
- numpy (numerical computing)
- librosa (audio processing)
- soundfile (audio I/O)

## First Transcription (2 minutes)

### Option 1: Command Line

```bash
asr-transcribe --input your_audio.wav --lang en --output result.json
```

### Option 2: Python Script

```python
from asr_transcriber import ASRPipeline

pipeline = ASRPipeline()
result = pipeline.process(
    audio_path="your_audio.wav",
    language="en",
    output_path="result.json"
)

print(f"Done! Transcribed {result['processing_info']['total_segments']} segments")
```

## Supported Languages

Use these language codes with `--lang` or `language=`:

- `en` - English
- `ko` - Korean
- `ja` - Japanese
- `zh` - Chinese
- `es` - Spanish
- `fr` - French
- `de` - German
- `ru` - Russian

## Common Use Cases

### 1. Transcribe with Metadata

```bash
asr-transcribe --input audio.wav --lang ko --metadata preprocessing_meta.json
```

### 2. Use Faster Model (Less Memory)

```bash
asr-transcribe --input audio.wav --lang en --model-size base --compute-type int8
```

### 3. CPU Mode (No GPU)

```bash
asr-transcribe --input audio.wav --lang ja --device cpu
```

### 4. Batch Processing

```bash
for file in *.wav; do
    asr-transcribe --input "$file" --lang ko --output "${file%.wav}.json"
done
```

### 5. Verbose Logging

```bash
asr-transcribe --input audio.wav --lang en --verbose
```

## Configuration Quick Reference

### Model Sizes

| Size | Speed | Accuracy | GPU Memory |
|------|-------|----------|-----------|
| tiny | Fastest | Low | <1GB |
| base | Fast | Medium | ~1GB |
| small | Medium | Good | ~2GB |
| medium | Slow | Better | ~5GB |
| large-v3 | Slowest | Best | ~6GB |

**Recommendation**: Use `large-v3` for production, `base` for testing

### Compute Types

| Type | Speed | Memory | Quality |
|------|-------|--------|---------|
| int8 | Fastest | Lowest | Good |
| float16 | Fast | Medium | Best |
| float32 | Slowest | Highest | Best |

**Recommendation**: Use `float16` for GPU, `int8` for CPU or low memory

### Device Selection

- `auto` - Automatically select GPU if available (recommended)
- `cuda` - Force GPU usage
- `cpu` - Force CPU usage

## Environment Variables (Optional)

Set these to avoid command-line arguments:

```bash
# Model settings
export ASR_MODEL_SIZE=large-v3
export ASR_DEVICE=auto
export ASR_COMPUTE_TYPE=float16

# Processing settings
export ASR_CHUNK_SIZE=600
export ASR_OVERLAP=30
export ASR_VAD_FILTER=true

# Logging
export ASR_LOG_LEVEL=INFO
```

Then just run:
```bash
asr-transcribe --input audio.wav --lang ko
```

## Output Format

Result JSON contains:

```json
{
  "processing_info": {
    "total_segments": 142,
    "audio_duration_seconds": 2850.5,
    "processing_time_seconds": 625.3,
    "processing_speed_ratio": 4.56
  },
  "quality_assessment": {
    "validation_passed": true,
    "quality_level": "high"
  },
  "segments": [
    {
      "id": 1,
      "start": 0.0,
      "end": 5.2,
      "text": "Your transcription here"
    }
  ]
}
```

## Troubleshooting

### Problem: "CUDA out of memory"

**Solution:**
```bash
export ASR_COMPUTE_TYPE=int8
export ASR_CHUNK_SIZE=300
```

### Problem: "Model download is slow"

**Solution:** First run downloads model (1-2GB). Subsequent runs are fast.

Pre-download:
```bash
python -c "from faster_whisper import WhisperModel; WhisperModel('large-v3')"
```

### Problem: "Processing is slow"

**Check GPU:**
```bash
nvidia-smi  # Should show GPU usage
```

**Check device setting:**
```bash
asr-transcribe --input audio.wav --lang en --verbose | grep "Using device"
# Should show: "Using device: cuda"
```

**Try smaller model:**
```bash
export ASR_MODEL_SIZE=base
```

### Problem: "Import errors"

**Solution:**
```bash
pip install -e .  # Reinstall in editable mode
```

## Next Steps

### For Production Use

1. **Read the full README**: `README.md`
2. **Review migration guide**: `docs/MIGRATION_GUIDE.md`
3. **Check implementation details**: `docs/IMPLEMENTATION_SUMMARY.md`
4. **Run tests**: `pytest tests/`

### For Development

1. **Install dev dependencies**: `pip install -e ".[dev]"`
2. **Run tests**: `pytest`
3. **Format code**: `black src/ tests/`
4. **Type check**: `mypy src/`

### For Advanced Usage

**Custom configuration:**
```python
from asr_transcriber import ASRPipeline, ASRConfig
from asr_transcriber.config import ModelConfig, ProcessingConfig

config = ASRConfig(
    model=ModelConfig(
        model_size="large-v3",
        device="cuda",
        compute_type="float16"
    ),
    processing=ProcessingConfig(
        chunk_size_seconds=600,
        overlap_seconds=30,
        vad_filter=True
    )
)

pipeline = ASRPipeline(config)
result = pipeline.process("audio.wav", language="ko")
```

**Error handling:**
```python
from asr_transcriber.exceptions import (
    AudioProcessingError,
    TranscriptionError
)

try:
    result = pipeline.process("audio.wav", "ko")
except AudioProcessingError as e:
    print(f"Audio error: {e.message}")
    print(f"Details: {e.context}")
except TranscriptionError as e:
    print(f"Transcription failed: {e.message}")
```

## Performance Tips

### For Speed

1. Use GPU: `--device cuda`
2. Use int8: `--compute-type int8`
3. Use smaller model: `--model-size base`

### For Quality

1. Use large-v3: `--model-size large-v3`
2. Use float16: `--compute-type float16`
3. Enable VAD (default)

### For Memory Efficiency

1. Use int8: `--compute-type int8`
2. Reduce chunks: `--chunk-size 300`
3. Use CPU if needed: `--device cpu`

## Getting Help

1. Check documentation in `docs/`
2. Review error messages (they include context)
3. Enable verbose logging: `--verbose`
4. Check implementation summary for architecture details

## Summary

**Minimal command:**
```bash
asr-transcribe --input audio.wav --lang en
```

**Recommended production command:**
```bash
asr-transcribe --input audio.wav --lang ko \
    --model-size large-v3 --compute-type float16 \
    --output result.json
```

**Performance-optimized command:**
```bash
asr-transcribe --input audio.wav --lang en \
    --model-size base --compute-type int8 \
    --device cuda
```

You're ready to go! For detailed documentation, see `README.md` and `docs/`.
