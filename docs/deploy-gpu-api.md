# HTTP API on NVIDIA GPUs (T4, RTX 2080 Ti, A100)

`transcribe-api` is a small FastAPI service: upload a recording, get back a
speaker-labelled transcript as JSON, TXT, SRT or VTT. This guide runs it in Docker
on one cloud VM with an NVIDIA T4; [Several GPUs on one server](#several-gpus-on-one-server)
covers a server such as 4× RTX 2080 Ti.

What the service does:

- `POST /transcribe` takes a multipart upload and returns the transcript. It requires
  `Authorization: Bearer <API_TOKEN>`.
- `GET /health` reports worker status, without a token. `GET /docs` is Swagger UI,
  served from files inside the package, so it works without internet.
- **Worker processes** run the transcriptions: `WORKERS_PER_GPU` per card (default 2),
  each pinned to one card. Every request takes a free worker; the rest wait.
- Each worker **loads the models at startup** and keeps them loaded. The first worker
  loads first, so a first start downloads the models only once.
- The server **refuses to start without `API_TOKEN`**, because a cloud VM is reachable
  from the internet.

## 1. Create the VM

Any provider with a T4 works. You need:

- **GPU:** 1× NVIDIA T4 (16 GB).
- **CPU and RAM:** 4 vCPUs and at least 16 GB RAM. Multilingual-v2 alone is a 1.6 GB
  checkpoint.
- **Disk:** at least 50 GB. The Docker image with PyTorch and CUDA is large, and the
  models take about 2 GB.
- **OS:** Ubuntu 22.04 or 24.04, ideally the provider's image with the **NVIDIA driver
  preinstalled** (usually called a "Deep Learning" or "GPU-optimized" image).
- **Firewall:** SSH (22), plus 443 if you add HTTPS (step 6) or 8000 for a quick test.

For example, AWS `g4dn.xlarge` or Google Cloud `n1-standard-4` with one
`nvidia-tesla-t4` accelerator. New accounts often have a GPU quota of 0, so request
an increase first.

## 2. Prepare the GPU for Docker

SSH into the VM and check the driver:

```bash
nvidia-smi
```

It should list a Tesla T4. If the command is missing, install the driver your
provider documents for its images.

Install Docker and the NVIDIA Container Toolkit, which lets containers use the GPU.
Follow NVIDIA's guide for your distribution:
<https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html>.
Then check that a container can see the GPU:

```bash
sudo docker run --rm --gpus all ubuntu nvidia-smi
```

## 3. Build the image

```bash
git clone https://github.com/GDaniil17/Speaker-aware-transcription-with-UI.git
cd Speaker-aware-transcription-with-UI
sudo docker build -f Dockerfile.api -t speaker-transcribe-api .
```

The Linux PyTorch wheels in `uv.lock` bundle CUDA, so the image needs no CUDA base
image. The first build downloads several GB.

## 4. Configure and start

Create a secrets file that only you can read:

```bash
umask 077
cat > api.env <<EOF
API_TOKEN=$(openssl rand -hex 32)
HF_TOKEN=hf_your_token_here
EOF
grep API_TOKEN api.env   # clients need this value
```

`HF_TOKEN` must belong to an account that accepted the terms of
[`pyannote/speaker-diarization-community-1`](https://huggingface.co/pyannote/speaker-diarization-community-1).
It is needed only for the first download.

Start the container. Models are kept in a named volume, so restarts skip the
download:

```bash
sudo docker run -d --name transcribe-api --gpus all --restart unless-stopped \
  --env-file api.env -v transcribe-models:/models \
  -p 127.0.0.1:8000:8000 speaker-transcribe-api
curl -s localhost:8000/health
```

`/health` shows `"status":"warming up"` while the workers load the models, then
`"status":"ok"` with the number of workers and the cards they use. The
port is bound to `127.0.0.1`: step 6 puts HTTPS in front of it. For a quick test from
your own computer, use an SSH tunnel instead of opening the port:

```bash
ssh -L 8000:localhost:8000 user@VM_ADDRESS
```

Optional settings for `api.env`:

| Variable | Default | Meaning |
| --- | --- | --- |
| `DEFAULT_ENGINE` | `gigaam` | Engine when a request names none |
| `DEFAULT_MODEL` | `gigaam-multilingual-v2-rnnt` | Model when a request names none |
| `MAX_UPLOAD_MB` | `1024` | Largest accepted upload |
| `GPUS` | `auto` | Cards to use, e.g. `0,1,2,3`; `auto` = every card `nvidia-smi` lists |
| `WORKERS_PER_GPU` | `2` | Worker processes per card, about 3 GB of GPU memory each |
| `GIGAAM_BATCH` | `16` | Speech pieces per GPU call for GigaAM (fastest on a T4) |
| `DEFAULT_CHANNELS` | `mix` | Stereo calls: `split` = one speaker per channel, no diarization |
| `WARMUP` | `1` | `0` = load models on each worker's first request instead of at startup |

## Several GPUs on one server

The same image uses every card it can see. For 4× RTX 2080 Ti (11 GB each), 2 workers
per card (8 in total) is the estimated sweet spot: the third worker on a card adds
almost nothing. Plan on at least 12–16 CPU threads for 8 workers.

```bash
sudo docker run -d --name transcribe-api --gpus all --restart unless-stopped \
  --env-file api.env -e GPUS=0,1,2,3 -e WORKERS_PER_GPU=2 \
  -v transcribe-models:/models -p 127.0.0.1:8000:8000 speaker-transcribe-api
watch -n 5 nvidia-smi   # every card should show 2 python processes
```

Run one `uvicorn` process (the image does): the workers are its child processes.
Several clients can send requests at once; with 8 workers, 8 run at the same time.

**A server without internet:** build the image and run it once on a machine with
internet, so the models land in the `transcribe-models` volume. Then move both:

```bash
sudo docker save speaker-transcribe-api | gzip > api-image.tar.gz
sudo docker run --rm --entrypoint tar -v transcribe-models:/models -v "$PWD":/out speaker-transcribe-api czf /out/models.tar.gz -C /models .
```

On the server, load both, then start with `HF_HUB_OFFLINE=1` added to `api.env`:

```bash
gunzip -c api-image.tar.gz | sudo docker load
sudo docker run --rm --entrypoint tar -v transcribe-models:/models -v "$PWD":/in speaker-transcribe-api xzf /in/models.tar.gz -C /models
```

## 5. Call it

```bash
curl -H "Authorization: Bearer $API_TOKEN" \
  -F file=@call.mp3 -F language=ru \
  http://localhost:8000/transcribe
```

Form fields, all optional except `file`:

| Field | Default | Values |
| --- | --- | --- |
| `file` | required | any audio or video FFmpeg can read |
| `engine` | `gigaam` | `gigaam`, `whisper`, `parakeet` |
| `model` | `gigaam-multilingual-v2-rnnt` | e.g. `gigaam-v4-rnnt`, `large-v3-turbo` |
| `language` | `auto` | a code the model supports (`ru`, `en`, `kk`, …) or `auto` |
| `diarize` | `true` | `false` skips speaker identification |
| `min_speakers` / `max_speakers` | `1` / `5` | speaker count limits |
| `response_format` | `json` | `json`, `txt`, `srt`, `vtt` |

The JSON response:

```json
{
  "engine": "gigaam",
  "model": "gigaam-multilingual-v2-rnnt",
  "language": "ru",
  "processing_seconds": 3.375,
  "speakers": ["Speaker 1", "Speaker 2"],
  "segments": [{"start": 1.666, "end": 6.59, "speaker": "Speaker 1", "text": "…"}]
}
```

From Python:

```python
import requests

with open("call.mp3", "rb") as f:
    response = requests.post(
        "https://api.example.com/transcribe",
        headers={"Authorization": f"Bearer {API_TOKEN}"},
        files={"file": f},
        data={"language": "ru", "response_format": "json"},
        timeout=3600,  # a long recording can take minutes
    )
response.raise_for_status()
for segment in response.json()["segments"]:
    print(segment["speaker"], segment["text"])
```

Errors:

| Status | Meaning |
| --- | --- |
| 400 | Unknown engine or model, unsupported language, or bad speaker limits |
| 401 | Missing or wrong token |
| 413 | Upload larger than `MAX_UPLOAD_MB` |
| 422 | Not decodable as audio |
| 503 | Speaker identification requested, but no `HF_TOKEN` and no cached model |
| 500 | Server-side failure, e.g. a failed model download or CUDA out of memory |

## 6. HTTPS

Serve the API over HTTPS so the token and recordings are encrypted in transit. With a
domain name pointing at the VM, [Caddy](https://caddyserver.com/docs/install) gets a
certificate automatically:

```bash
sudo caddy reverse-proxy --from api.example.com --to localhost:8000
```

Open port 443 (and 80, for the certificate check) in the firewall. Keep 8000 closed:
the container only listens on `127.0.0.1`.

## Operating notes

- **First start is slow.** The first worker downloads the models (Multilingual-v2 about
  1.6 GB, plus pyannote and Silero VAD) into the `transcribe-models` volume; later starts
  only load them, about a minute for all workers.
- **Requests are synchronous.** The client waits until the transcript is ready. A Colab
  T4 transcribed and diarized a 1 h 14 min recording in one run, but this guide has no
  measured T4 timing. Give clients and any proxy a long timeout. For many users or very
  long files, add a job queue rather than raising timeouts further.
- **GigaAM batches 16 speech pieces per GPU call** (`GIGAAM_BATCH`). On a Colab T4 this
  was 58% faster than one piece at a time, with at least 99.3% word agreement.
- **Logs:** `sudo docker logs -f transcribe-api`. **Update:** `git pull`, rebuild, then
  `sudo docker rm -f transcribe-api` and the `docker run` command again; the model
  volume is kept.
- **Cost:** a T4 VM is billed while it runs, even when idle. Stop it when unused.
