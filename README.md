# Inference server voor beeldgeneratie

Een Docker-image die beelden maakt met open source modellen van Hugging Face, met of zonder LoRA.
De API lijkt op die van OpenAI en Together. Eén container hoort bij één GPU en doet één taak tegelijk.

Trainen hoort hier niet bij: dat doet de aparte `ai-toolkit`-image.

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

## Een beeld maken

Alles behalve `/health` vraagt `Authorization: Bearer <API_KEY>`.

```bash
curl -k https://localhost:8000/v1/images/generations \
  -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json" \
  -d '{"model": "stable-diffusion-v1-5/stable-diffusion-v1-5", "prompt": "a red cat", "size": "512x512"}'
```

| Veld | Verplicht | Betekenis |
|---|---|---|
| `model` | ja | Hugging Face-repo. Wordt zelf gedownload als die er nog niet staat |
| `prompt` | ja | Maximaal 4000 tekens |
| `n` | | Aantal beelden, 1 tot 4 |
| `size` of `width` + `height` | | Bijvoorbeeld `"1024x1024"`. Maximaal 2048, deelbaar door 8 |
| `steps`, `seed`, `guidance_scale`, `negative_prompt` | | Niet ingevuld betekent de standaard van het model |
| `image_loras` | | Maximaal 3: `[{"path": "<lora id>", "scale": 0.8}]`, `scale` van 0 tot 4 |
| `response_format` | | Alleen `b64_json` |

Niet elk model kent elk veld. Stuur je er een die het model niet kent, dan krijg je `unsupported_param`.
Onbekende velden geven altijd een fout, zodat een typfout niet stil een verkeerd beeld oplevert.

### Antwoord: altijd binnen 30 seconden

- **Klaar:** `200` met `{"id", "created", "model", "object": "list", "data": [{"index", "b64_json"}]}`.
- **Nog bezig:** `202` met `{"id", "status", "queue_position", "data": []}`. De taak loopt door.

`status` is `queued`, `downloading`, `loading` of `generating`. Daarom is een client dit:

```python
r = requests.post(f"{node}/v1/images/generations", json=body, headers=auth)
while r.status_code == 202:
    time.sleep(2)
    r = requests.get(f"{node}/v1/images/generations/{r.json()['id']}", headers=auth)
r.raise_for_status()
image_bytes = base64.b64decode(r.json()["data"][0]["b64_json"])
```

Blijf vragen: een wachtende taak waar 5 minuten niemand naar vraagt, wordt overgeslagen. Een resultaat
blijft 10 minuten bewaard.

**OpenAI-SDK:** werkt met `OpenAI(base_url=f"{node}/v1", api_key=...)` en
`client.images.generate(model=..., prompt=..., extra_body={"image_loras": [...]})`. De SDK kent geen
`202`: bij een lange taak is `data` leeg en moet je zelf de GET doen.

## LoRA gebruiken

De backend stuurt de LoRA zelf naar de node. Er is dus geen URL die iemand kan onderscheppen, en de
node hoeft de backend nooit te bereiken.

```bash
curl -k https://localhost:8000/v1/loras -H "Authorization: Bearer $API_KEY" \
  --data-binary @my_lora.safetensors
# {"id": "<sha256>", "object": "lora", "bytes": 12345}
```

Gebruik dat `id` als `path` in `image_loras`. Het is de SHA-256 van het bestand, dus je kunt het ook
zelf uitrekenen.

- **`404 lora_not_found`:** opnieuw uploaden en de aanvraag nog eens sturen. Dit gebeurt na een herstart
  of als de oudste LoRA plaats moest maken.
- **Verwijderen:** `DELETE /v1/loras/{id}` op **elke** node. Mag je veilig herhalen.
- **Alleen `.safetensors`**, maximaal 1 GB. De LoRA staat in het geheugen (tmpfs), niet op schijf.
- **Zet swap uit op gehuurde nodes:** anders kan tmpfs toch op schijf komen. De beheerder van een node
  kan in theorie in het geheugen kijken.

## Node kiezen

De server kiest geen node, dat doet de backend met deze twee endpoints:

```jsonc
// GET /v1/status
{ "state": "generating",     // idle | downloading | loading | generating | unloading
  "loaded_model": "black-forest-labs/FLUX.2-klein-4B",
  "offload": "none",         // none | model | sequential, hoe verder hoe trager
  "queue": ["stabilityai/stable-diffusion-xl-base-1.0"],   // wachtende modellen, null = unload
  "loras": ["<sha256>"],
  "gpu": { "name": "...", "vram_total_mb": 24576, "vram_used_mb": 13100 } }

// GET /v1/models: wat er volledig gedownload is, zoals `ollama list`
{ "object": "list",
  "data": [{ "id": "black-forest-labs/FLUX.2-klein-4B", "object": "model", "size_mb": 13300, "loaded": true }] }
```

Een goede keuze: de node waar het laatste model in `queue` (of anders `loaded_model`) al hetzelfde is,
met de kortste `queue`. Daarna een node waar het model in `/v1/models` staat. Een nieuw model
downloaden houdt die GPU lang bezig.

## Training op dezelfde GPU

Een GPU kan niet goed tegelijk trainen en genereren.

1. Stuur zolang geen aanvragen naar die GPU.
2. `POST /v1/unload`. Dit sluit aan in de wachtrij en geeft `200` of `202`, net als een beeld.
3. Start de training pas na de `200`.

Na de training werkt de eerste aanvraag gewoon weer: die laadt het model opnieuw.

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

## Fouten

Altijd in de vorm `{"error": {"message", "type", "code"}}`.

| Code | Status | Wat te doen |
|---|---|---|
| `invalid_api_key` | 401 | Sleutel controleren |
| `invalid_request`, `not_found` | 400, 404, 405 | Aanvraag aanpassen |
| `unsupported_param` | 400 | Dit model kent dat veld niet: weglaten |
| `model_not_found` | 404 | Repo bestaat niet of is privé |
| `model_gated` | 403 | Toegang vragen op Hugging Face en `HF_TOKEN` zetten |
| `model_unsupported` | 400 | Geen diffusers-repo met safetensors, of geen tekst-naar-beeld |
| `model_download_failed` | 502 | Nog eens proberen, de download gaat verder waar hij was |
| `model_load_failed` | 502 | Serverlog bekijken |
| `lora_not_found` | 404 | Opnieuw uploaden |
| `lora_incompatible` | 422 | LoRA hoort bij een ander basismodel |
| `invalid_lora`, `lora_too_large`, `length_required` | 422, 413, 411 | Bestand controleren |
| `job_not_found` | 404 | Aanvraag opnieuw sturen |
| `queue_full` | 503 | Andere node, of wachten (`Retry-After`) |
| `gpu_out_of_memory` | 503 | Kleiner formaat of andere node |
| `disk_full` | 507 | Ruimte maken, zie [Schijfruimte](#schijfruimte) |
| `generation_failed` | 500 | Serverlog bekijken |

Bij elke fout blijft de server draaien en wordt de volgende taak gewoon verwerkt.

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
pip install -r requirements.txt -r requirements-dev.txt
pytest test_server.py        # zonder GPU, torch of internet

pip install torch
pytest test_integration.py   # echte diffusers met kleine modellen op de CPU, met internet
```

Op een echte GPU test `e2e_check.py` alle endpoints en bewaart de beelden in `e2e_output/`:

```bash
python e2e_check.py --key "$API_KEY" --cert certs/cert.pem \
  --lora my_lora.safetensors --lora-prompt "<triggerwoord> een prompt die de LoRA laat zien" \
  --model2 hf-internal-testing/tiny-sdxl-pipe
```

Standaard test het met SD 1.5. Geef `--model` mee voor een ander model, en dan ook een LoRA voor dat
model.

Bekijk de LoRA-beelden ook zelf: "het beeld is anders" zegt niet dat de stijl klopt. Een LoRA werkt vaak
alleen goed met het triggerwoord en de woorden waarmee hij getraind is.
