# Inference server voor beeldgeneratie

Een Docker-image die beelden maakt met open source modellen van Hugging Face, met of zonder LoRA.
De API lijkt op die van OpenAI en Together. Eén container hoort bij één GPU en doet één taak tegelijk.

Trainen hoort hier niet bij: dat doet de aparte `ai-toolkit`-image.

## Mappen

| Pad | Inhoud |
|---|---|
| `app/` | De server (`server.py`) en de pakketten voor de image (`requirements.txt`) |
| `docs/API.md` | Beschrijving van alle API-endpoints |
| `tests/` | Tests zonder GPU, tests met echte diffusers, en `e2e_check.py` voor een echte GPU |
| `Dockerfile`, `compose.yaml` | Image bouwen en starten, met de profielen `nvidia`, `amd` en `amd-wsl` |
| `.env.example` | Voorbeeld voor `.env` (API-sleutel, TLS) |
| `memory/` | Notities voor Claude over hoe de code in elkaar zit |
| `certs/`, `.env` | Je eigen certificaat en sleutel, niet in git |

## Starten

```bash
cp .env.example .env       # vul API_KEY in: openssl rand -hex 32
docker compose --profile nvidia up -d --build
curl -k https://localhost:8000/health
```

| Profiel | Voor |
|---|---|
| `nvidia` | NVIDIA op Linux. Host heeft de driver en de NVIDIA-container-toolkit nodig |
| `amd` | AMD op Linux. Zet `RENDER_GID` en `VIDEO_GID` in `.env` (`getent group render video`) |
| `amd-wsl` | AMD op Windows via WSL2, zie [AMD op Windows](#amd-op-windows) |

**Meerdere GPU's:** één container per GPU. De downloads worden gedeeld.

```bash
GPU_ID=1 PORT=8001 docker compose -p gpu1 --profile nvidia up -d
```

**Zonder TLS testen op je eigen pc:** maak `TLS_CERT` en `TLS_KEY` leeg in `.env` en zet `ALLOW_HTTP=1`.
Gebruik dan `http://` in de voorbeelden.

## TLS

De server start niet zonder TLS, omdat de LoRA's en de API-sleutel anders leesbaar over het netwerk
gaan. Maak per node een certificaat:

```bash
mkdir -p certs
openssl req -x509 -newkey rsa:2048 -nodes -days 825 -keyout certs/key.pem -out certs/cert.pem \
  -subj "/CN=node1" -addext "subjectAltName=DNS:node1,IP:10.0.0.5"
sudo chown 1000:1000 certs/key.pem && chmod 600 certs/key.pem    # de container draait als uid 1000
```

Geef `cert.pem` aan de backend, bijvoorbeeld `requests.post(..., verify="cert.pem")`. De `-k` in de
curl-voorbeelden slaat die controle over: gebruik buiten testen `--cacert certs/cert.pem`.

## API

Volledige beschrijving van alle endpoints, velden, antwoorden en foutcodes: [docs/API.md](docs/API.md).

```bash
curl -k https://localhost:8000/v1/images/generations   -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json"   -d '{"model": "stable-diffusion-v1-5/stable-diffusion-v1-5", "prompt": "a red cat", "size": "512x512"}'
```

Duurt een taak langer dan 30 seconden, dan krijg je `202` met een `id`. Vraag daarmee het resultaat op,
zie [Lange taken](docs/API.md#lange-taken-200-of-202).

## Model past niet op de GPU

Dit regelt de server zelf. Bij te weinig VRAM probeert hij dezelfde aanvraag opnieuw met de volgende
stap, en onthoudt welke stap werkte per model en beeldformaat:

| Stap (`offload`) | Wat | Snelheid |
|---|---|---|
| `none` | Alles op de GPU | Snelst |
| `model` | Alleen het actieve onderdeel op de GPU | Iets trager |
| `sequential` | Per laag op de GPU | Veel trager |

Past het op geen enkele stap, dan krijg je `gpu_out_of_memory`. Bij `sequential` moet het model in het
gewone geheugen passen. Past dat niet, dan stopt de container en start hij vanzelf opnieuw. De client
krijgt dan `job_not_found` en kan de aanvraag nog eens sturen.

## Modellen

- `model` moet een Hugging Face-repo zijn in diffusers-format (met `model_index.json`) en met
  safetensors. Losse `.safetensors`-bestanden, GGUF en andere sites werken niet.
- De server voert geen code uit een repo uit en laadt geen pickle-bestanden.
- Iedereen met de API-sleutel kan downloads starten. Geef de sleutel dus alleen aan de backend, en laat
  de backend bepalen welke modellen studenten mogen kiezen.
- Een eenmaal gedownload model werkt ook als Hugging Face onbereikbaar is, en verandert niet meer vanzelf.

### Schijfruimte

Modellen blijven op het volume `inference-models` staan. Handmatig opruimen:

```bash
docker compose --profile nvidia exec nvidia hf cache ls
docker compose --profile nvidia exec nvidia hf cache rm model/<eigenaar>/<naam>
```

Staat het model daarna toch weer in een aanvraag, dan wordt het opnieuw gedownload.

## AMD op Windows

Getest met een RX 7800 XT op Windows 10 en Docker Desktop. In WSL hoef je niets te installeren: de image
bevat [librocdxg](https://github.com/ROCm/librocdxg). Je hebt een recente Adrenalin-driver nodig en een
kaart van [AMD's WSL-lijst](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/wsl/wsl_compatibility.html).

```bash
docker compose --profile amd-wsl up -d --build
docker compose --profile amd-wsl exec amd-wsl python3 -c   "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

**In Git Bash:** zet eerst `export MSYS_NO_PATHCONV=1`, anders verminkt die de paden.

**Om te testen, niet voor productie.** Gebruik een klein model dat ruim op de kaart past, zoals
`stable-diffusion-v1-5/stable-diffusion-v1-5`. Daarmee duurt een beeld van 512x512 ongeveer 4 seconden
op een RX 7800 XT.

- **Te groot model:** FLUX.2 klein 4B (ongeveer 16 GB) past niet helemaal op 16 GB. Dan moet er per
  beeld gekopieerd worden, en via WSL gaat dat met maar 0,13 GB/s, dus duurt een beeld ongeveer 110
  seconden.
- **Eerste keer per beeldformaat:** AMD bouwt dan zijn rekenkernels op, wat 1 tot 3 minuten kost. Ze
  blijven bewaard op het volume, dus na een herstart kost hetzelfde formaat geen extra tijd meer.
- **Schijfruimte:** de image is 46 GB en staat op de schijf van Docker Desktop, samen met de modellen.
- **Geheugenzuinige attention:** de AMD-profielen zetten `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`.
  Zonder die instelling vraagt één beeld 8 tot 16 GB extra en krijg je `gpu_out_of_memory`.

## Op een gehuurde GPU (Leafcloud)

Dezelfde image draait op een gehuurde GPU in Nederland, bijvoorbeeld een NVIDIA A30 (24 GB) bij
Leafcloud in Amsterdam. Je krijgt een Ubuntu-VM met SSH.

1. Installeer Docker en de NVIDIA-container-toolkit. Controleer met `nvidia-smi`.
2. Open alleen poort 8000, en alleen voor de backend.
3. Maak een certificaat en start met het profiel `nvidia`.
4. Zet swap uit: `sudo swapoff -a`.

In de backend verandert alleen de URL.

## Tests

```bash
pip install -r app/requirements.txt -r tests/requirements.txt
pytest tests/test_server.py        # zonder GPU, torch of internet

pip install torch
pytest tests/test_integration.py   # echte diffusers met kleine modellen op de CPU, met internet
```

Op een echte GPU test `tests/e2e_check.py` alle endpoints en bewaart de beelden in `e2e_output/`:

```bash
python tests/e2e_check.py --key "$API_KEY" --cert certs/cert.pem \
  --lora my_lora.safetensors --lora-prompt "<triggerwoord> een prompt die de LoRA laat zien" \
  --model2 hf-internal-testing/tiny-sdxl-pipe
```

Standaard test het met SD 1.5. Geef `--model` mee voor een ander model, en dan ook een LoRA voor dat
model.

Bekijk de LoRA-beelden ook zelf: "het beeld is anders" zegt niet dat de stijl klopt. Een LoRA werkt vaak
alleen goed met het triggerwoord en de woorden waarmee hij getraind is.
