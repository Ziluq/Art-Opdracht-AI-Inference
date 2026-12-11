# Inference server voor beeldgeneratie

Een Docker-image die beelden maakt met open source modellen van Hugging Face, met of zonder LoRA.
De API lijkt op die van OpenAI en Together. Eén container hoort bij één GPU en doet één taak tegelijk.

Trainen hoort hier niet bij: dat doet de aparte `ai-toolkit`-image.

**Inhoud:** [Mappen](#mappen) · [Starten](#starten) · [SSL](#ssl-via-een-proxy) ·
[Model past niet op de GPU](#model-past-niet-op-de-gpu) · [Modellen](#modellen) · [LoRA's](#loras) ·
[API](#api) · [AMD op Windows](#amd-op-windows) · [Leafcloud](#op-een-gehuurde-gpu-leafcloud) ·
[Tests](#tests)

## Mappen

| Pad | Inhoud |
|---|---|
| `app/` | De server (`server.py`) en de pakketten voor de image (`requirements.txt`) |
| `tests/` | Tests zonder GPU, tests met echte diffusers, en `e2e_check.py` voor een echte GPU |
| `Dockerfile` | De image, voor NVIDIA en AMD |
| `compose.nvidia.yaml`, `compose.amd.yaml` | De hele stack starten, per merk GPU |
| `push-nvidia.bat`, `push-amd.bat` | Een image bouwen en naar Docker Hub pushen |
| `.env.example` | Voorbeeld voor `.env`, met uitleg bij elke instelling |
| `memory/` | Notities voor Claude over hoe de code in elkaar zit |
| `.env` | Je eigen instellingen en wachtwoorden, niet in git |
| `ai-toolkit/` | Trainingssets en getrainde LoRA's van ai-toolkit (NVIDIA), maakt compose zelf aan, niet in git |
| `CHANGELOG.md` | Wat er per versie veranderd is |

## Starten

Er is een image per merk GPU op Docker Hub: `jsimons/image-infrence-server:nvidia` en
`jsimons/image-infrence-server:amd`. Kies in `.env` met `COMPOSE_FILE` welk compose-bestand deze machine
gebruikt. Daarna is het overal `docker compose`, zonder `-f`.

```bash
cp .env.example .env       # vul API_KEY in, bij NVIDIA ook AI_TOOLKIT_AUTH: openssl rand -hex 32
docker compose up -d
curl http://localhost:8000/health
```

| `.env` | Voor |
|---|---|
| `COMPOSE_FILE=compose.nvidia.yaml` | NVIDIA op Linux. Host heeft de driver en de NVIDIA-container-toolkit nodig |
| `COMPOSE_FILE=compose.amd.yaml` en `COMPOSE_PROFILES=linux` | AMD op Linux. Zet `RENDER_GID` en `VIDEO_GID` (`getent group render video`) |
| `COMPOSE_FILE=compose.amd.yaml` en `COMPOSE_PROFILES=wsl` | AMD op Windows via WSL2, zie [AMD op Windows](#amd-op-windows) |

De server heet `inference` (bij AMD op Windows `inference-wsl`), bijvoorbeeld in `docker compose logs inference`.

**Meerdere GPU's** (NVIDIA en AMD op Linux): één container per GPU. De downloads worden gedeeld. Zet
de servicenaam erachter, anders start je Ollama en ai-toolkit nog een keer op dezelfde poorten.

```bash
GPU_ID=1 PORT=8001 docker compose -p gpu1 up -d inference
```

Een eerste beeld:

```bash
curl http://localhost:8000/v1/images/generations \
  -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json" \
  -d '{"model": "stable-diffusion-v1-5/stable-diffusion-v1-5", "prompt": "a red cat", "size": "512x512"}'
```

Duurt een taak langer dan 30 seconden, dan krijg je `202` met een `id`. Vraag daarmee het resultaat op,
zie [Lange taken](#lange-taken-200-of-202).

### Hele stack: met Ollama en ai-toolkit

Beide compose-bestanden starten deze server samen met Ollama. Alleen de NVIDIA-versie heeft ook
`ai-toolkit` (LoRA's trainen), want daar bestaat geen AMD-image van. `AI_TOOLKIT_AUTH` in `.env` is het
wachtwoord van de ai-toolkit-site.

| Dienst | Adres | NVIDIA | AMD Linux | AMD Windows |
|---|---|---|---|---|
| Inference server | `http://localhost:8000` | ja | ja | ja |
| Ollama | `http://localhost:11434` | ja | ja | ja |
| ai-toolkit | `http://localhost:8675` | ja, driver 580 of nieuwer | nee | nee |

- **Alleen lokaal.** Alle poorten luisteren standaard alleen op `127.0.0.1`, zie [SSL](#ssl-via-een-proxy).
  Let op: Ollama heeft geen wachtwoord.
- **Eén GPU voor alles.** Roep voor een training `POST /v1/unload` aan, zie [Trainen](#wat-de-backend-moet-doen).
  Ollama haalt een model na 5 minuten zonder gebruik zelf van de GPU.
- **Bestanden van ai-toolkit** staan op de host in `ai-toolkit/datasets` en `ai-toolkit/output`. De
  lijst met trainingen in de site staat in de container en is weg als je die opnieuw maakt.
- **AMD op Windows** start de inference server en Ollama (`ollama-wsl`), allebei op de GPU. Ollama's eigen
  ROCm-build mist `librocdxg`; de eenmalige service `rocdxg` kopieert hem uit onze image naar een volume.
  Een model ophalen: `docker compose exec ollama-wsl ollama pull qwen3-vl:4b-instruct`.

### Image pushen

Na een wijziging aan de server: bouw de images en zet ze op Docker Hub. Daarna haalt elke machine de
nieuwe versie op met `docker compose pull` en `docker compose up -d`.

```bat
docker login
push-nvidia.bat
push-amd.bat
```

De AMD-image is ongeveer 46 GB. Hij werkt op Linux en via WSL: `librocdxg` voor WSL zit erin, maar doet
alleen iets als `HSA_ENABLE_DXG_DETECTION=1` staat, en dat zet alleen `inference-wsl`.

## SSL via een proxy

De poorten van de stack praten gewoon HTTP. SSL doet een proxy of tunnel ervoor, met een echt
certificaat. Je applicatie praat met de proxy (`https://<jouw domein>`) en heeft dus geen eigen
certificaatbestand nodig. Zonder versleuteling gaan de API-sleutel en de LoRA's leesbaar over het netwerk,
dus laat nooit iets van buiten direct met de poorten praten.

| Waar draait de proxy? | `STACK_BIND` in `.env` | Verder |
|---|---|---|
| Op deze server, bijvoorbeeld `cloudflared` op de host | `127.0.0.1` (standaard) | Niets |
| Op een andere machine, bijvoorbeeld een centrale nginx | `0.0.0.0` | Firewall: poorten alleen open voor het IP van de proxy. Proxy en server op een privénetwerk of VPN, want daartussen is het verkeer onversleuteld |

De compose-bestanden zetten daarom `ALLOW_HTTP=1`. Zonder die instelling weigert de server te starten
zonder TLS. De server kan TLS ook zelf doen met `TLS_CERT` en `TLS_KEY`, maar de compose-bestanden
gebruiken dat niet.

**Lange taken:** zet de timeout van de proxy op minstens 60 seconden. De server antwoordt altijd
binnen 30 seconden, zie [Lange taken](#lange-taken-200-of-202).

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
docker compose exec inference hf cache ls       # AMD op Windows: inference-wsl
docker compose exec inference hf cache rm model/<eigenaar>/<naam>
```

Staat het model daarna toch weer in een aanvraag, dan wordt het opnieuw gedownload.

## LoRA's

Een LoRA is een klein bestand dat een basismodel een eigen stijl geeft, bijvoorbeeld die van het
portfolio van een student. Je traint hem met de aparte `ai-toolkit`-image. Deze server gebruikt alleen
het `.safetensors`-bestand dat daaruit komt.

### Hoe de server ermee omgaat

- **De backend stuurt het bestand** met [`POST /v1/loras`](#post-v1loras). Het `id` is de SHA-256 van
  het bestand. De node hoeft de backend dus niet te kunnen bereiken.
- **Alleen in het geheugen.** De node bewaart LoRA's in een `tmpfs` van `LORA_MEMORY` (standaard 8 GB),
  nooit op schijf. Na een herstart zijn ze weg. Is het geheugen vol, dan verdwijnt eerst de LoRA die het
  langst niet gebruikt is. Een node is dus een tijdelijke kopie, geen opslag.
- **Per taak erop en eraf.** Een aanvraag mag 3 LoRA's hebben, elk met een eigen `scale`. Na de taak
  haalt de server ze eraf. Lukt dat niet, dan haalt hij het hele model van de GPU. Zo komt de LoRA van
  de ene student nooit in het beeld van een andere.
- **Controle op het basismodel.** Passen de lagen niet, bijvoorbeeld een SD 1.5-LoRA op SDXL, dan krijg
  je `422 lora_incompatible`. Een variant van hetzelfde model, zoals een SD 1.5-LoRA op DreamShaper, heeft
  dezelfde lagen en wordt **niet** geweigerd. Het beeld komt er dan wel, maar de stijl wijkt vaak af.
- **Geen studenten.** De server weet niet van wie een LoRA is. Iedereen met de API-sleutel kan elk `id`
  gebruiken. Die controle hoort in de backend.

### Wat de backend moet doen

De backend is de eigenaar van de LoRA's: hij bewaart ze, controleert wie ze mag gebruiken en stuurt ze
naar een node als dat nodig is.

**Basismodel.** Een LoRA werkt alleen goed op het model waarop hij getraind is, en je kunt hem niet
omzetten naar een ander model.

- Kies één basismodel voor de opdracht en train elke LoRA daarop. Dat scheelt GPU-tijd, en het model
  blijft op de GPU staan.
- Bied je een tweede model aan, dan heeft elke student daar een eigen LoRA voor nodig.
- De backend vult `model` zelf in met het basismodel van de LoRA. De student kiest dat niet.
- Bewaar ook de trainingsset (de beelden en hun beschrijvingen). Dan kun je later voor een ander model
  opnieuw trainen zonder de student om zijn werk te vragen.

**Trainen.**

1. Stuur geen aanvragen meer naar de GPU, roep [`POST /v1/unload`](#post-v1unload) aan en wacht op `200`.
2. Laat `ai-toolkit` trainen.
3. Haal het `.safetensors`-bestand op en sla het op, zie hieronder.
4. Daarna kan de GPU weer beelden maken. De eerste aanvraag laadt het model vanzelf.

**Opslaan.** Zet het bestand op schijf als `<sha256>.safetensors` en de rest in een tabel:

| Veld | Waarom |
|---|---|
| `student_id` | Wie de LoRA mag gebruiken |
| `name` | Naam voor de student |
| `sha256` | Bestandsnaam op schijf en `id` op de node. Niet uniek: twee rijen kunnen hetzelfde bestand hebben |
| `base_model` | Het model van de training. In de config van `ai-toolkit` is dat `model.name_or_path` |
| `trigger_word` | Woord voor in de prompt. Zonder dit woord doet een LoRA vaak weinig |
| `dataset_id` | De trainingsset, om later opnieuw te kunnen trainen |

Neem `base_model` en `trigger_word` over uit de config van de training. Schrijf ze niet later met de
hand over, want dan kan er een typfout in sluipen.

```python
import hashlib, shutil
from pathlib import Path

LORA_DIR = Path("/data/loras")

def save_lora(src, student_id, name, base_model, trigger_word, dataset_id, db):
    if Path(src).stat().st_size > 1024**3:  # de node weigert alles boven 1 GB
        raise ValueError("LoRA groter dan 1 GB")
    with open(src, "rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    dest = LORA_DIR / f"{sha}.safetensors"
    if not dest.exists():
        shutil.copyfile(src, dest)
    db.execute("INSERT INTO loras (student_id, name, sha256, base_model, trigger_word, dataset_id)"
               " VALUES (?, ?, ?, ?, ?, ?)", (student_id, name, sha, base_model, trigger_word, dataset_id))
    return sha
```

**Een beeld maken.**

1. Controleer of de LoRA van deze student is.
2. Kies een node met [`GET /v1/status`](#get-v1status). Het snelst is een node die het basismodel al
   heeft geladen, of de LoRA al in `loras` heeft staan.
3. Stuur de aanvraag met het basismodel, het triggerwoord in de prompt en de LoRA in `image_loras`.
4. Krijg je `404 lora_not_found`, upload de LoRA dan en stuur de aanvraag nog eens. Dezelfde LoRA geeft
   altijd hetzelfde `id`, dus nog eens uploaden kan geen kwaad. Reken hier altijd op: ook als de LoRA
   net nog in `loras` stond, kan de node hem daarna kwijtraken.
5. Krijg je `202`, vraag dan het resultaat op tot je `200` krijgt, zie [Lange taken](#lange-taken-200-of-202).

Na de training hoef je een LoRA niet meteen naar alle nodes te sturen. Uploaden als de node erom vraagt
is genoeg.

```python
def upload_lora(node, sha):
    # Het bestand zelf als body: data= en niet files=, want multipart werkt niet.
    # Met een open bestand zet requests zelf de verplichte Content-Length.
    with open(LORA_DIR / f"{sha}.safetensors", "rb") as f:
        r = requests.post(f"{node}/v1/loras", data=f, headers=auth)
    r.raise_for_status()

def generate(node, lora, prompt):
    body = {"model": lora.base_model,
            "prompt": f"{lora.trigger_word} {prompt}",
            "image_loras": [{"path": lora.sha256, "scale": 1.0}]}
    r = requests.post(f"{node}/v1/images/generations", json=body, headers=auth)
    if r.status_code == 404 and r.json()["error"]["code"] == "lora_not_found":
        upload_lora(node, lora.sha256)
        r = requests.post(f"{node}/v1/images/generations", json=body, headers=auth)
    return r  # bij 202: zie Lange taken
```

**Verwijderen.** Verwijder de rij, roep [`DELETE /v1/loras/{id}`](#delete-v1lorasid) aan op **elke**
node, en verwijder het bestand pas als geen andere rij er nog naar verwijst.

## API

De HTTP-API: beelden maken, LoRA's beheren en de status van een node opvragen. De vorm lijkt op die van
OpenAI (`/v1/images/generations`). Daarbovenop komen de extra velden van Together, zoals `image_loras`.

Eén server hoort bij één GPU en doet één taak tegelijk. Aanvragen wachten in een wachtrij en worden
op volgorde afgehandeld.

### Overzicht

| Methode | Pad | Doel |
|---|---|---|
| `POST` | [`/v1/images/generations`](#post-v1imagesgenerations) | Beeld maken |
| `GET` | [`/v1/images/generations/{id}`](#get-v1imagesgenerationsid) | Stand of resultaat van een taak opvragen |
| `POST` | [`/v1/loras`](#post-v1loras) | LoRA uploaden |
| `DELETE` | [`/v1/loras/{id}`](#delete-v1lorasid) | LoRA verwijderen |
| `GET` | [`/v1/models`](#get-v1models) | Gedownloade modellen |
| `GET` | [`/v1/status`](#get-v1status) | Geladen model, wachtrij en GPU |
| `POST` | [`/v1/unload`](#post-v1unload) | GPU vrijmaken, bijvoorbeeld voor training |
| `GET` | [`/health`](#get-health) | Draait de server? |

### Algemeen

- **Adres:** het adres van je proxy voor deze node, bijvoorbeeld `https://node1.example.nl`. De node
  zelf praat HTTP op poort 8000, zie [SSL](#ssl-via-een-proxy).
- **Sleutel:** elk endpoint behalve `/health` vraagt `Authorization: Bearer <API_KEY>`. Zonder of met
  een verkeerde sleutel krijg je `401 invalid_api_key`.
- **JSON:** in de requests en de antwoorden, behalve bij het uploaden van een LoRA.
- **Onbekende velden geven een fout.** Een typfout zoals `image_lora` levert dus geen beeld zonder
  LoRA op, maar `400 invalid_request`.
- **Fouten hebben altijd deze vorm**, zie [Fouten](#fouten):

  ```json
  {"error": {"message": "...", "type": "api_error", "code": "queue_full"}}
  ```

### Lange taken: 200 of 202

Een taak kan van een paar seconden tot een half uur duren, als een model eerst gedownload moet worden.
Daarom antwoordt de server **altijd binnen 30 seconden**:

- **`200`:** de taak is klaar en het antwoord bevat het resultaat.
- **`202`:** de taak loopt nog. Het antwoord bevat een `id`. Vraag daarmee de stand op met
  [`GET /v1/images/generations/{id}`](#get-v1imagesgenerationsid), tot je `200` of een fout krijgt.
  De header `Retry-After: 2` geeft aan hoe lang je kunt wachten.

```json
{"id": "5f0c...", "status": "downloading", "queue_position": 0, "data": []}
```

| `status` | Betekenis |
|---|---|
| `queued` | Wacht in de wachtrij. `queue_position` 1 betekent: hierna aan de beurt |
| `downloading` | Model wordt van Hugging Face gedownload |
| `loading` | Model wordt op de GPU gezet |
| `generating` | Beeld wordt gemaakt |
| `unloading` | GPU wordt vrijgemaakt (alleen bij `/v1/unload`) |

`queue_position` is `0` zolang de taak zelf bezig is.

**Blijf vragen.** Een wachtende taak waar 5 minuten lang niemand naar vraagt, slaat de server over.
Een klaar resultaat blijft 10 minuten bewaard. Daarna krijg je `404 job_not_found` en moet je de
aanvraag opnieuw sturen. Dat geldt ook na een herstart van de server, want taken staan alleen in het
geheugen.

Een complete client:

```python
import base64, time, requests

node = "https://node1.example.nl"  # via je proxy
auth = {"Authorization": f"Bearer {API_KEY}"}
body = {"model": "stable-diffusion-v1-5/stable-diffusion-v1-5", "prompt": "a red cat", "size": "512x512"}

r = requests.post(f"{node}/v1/images/generations", json=body, headers=auth)
while r.status_code == 202:
    time.sleep(2)
    r = requests.get(f"{node}/v1/images/generations/{r.json()['id']}", headers=auth)
r.raise_for_status()
png = base64.b64decode(r.json()["data"][0]["b64_json"])
```

---

### POST /v1/images/generations

Maakt één of meer beelden.

```bash
curl https://node1.example.nl/v1/images/generations \
  -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json" \
  -d '{"model": "stable-diffusion-v1-5/stable-diffusion-v1-5", "prompt": "a red cat", "size": "512x512", "seed": 42}'
```

#### Velden

| Veld | Type | Verplicht | Regels |
|---|---|---|---|
| `model` | string | ja | Hugging Face-repo als `eigenaar/naam`. Staat die nog niet op de node, dan downloadt de server hem eerst |
| `prompt` | string | ja | 1 tot 4000 tekens |
| `n` | int | | Aantal beelden, 1 tot 4. Standaard 1 |
| `size` | string | | `"BREEDTExHOOGTE"`, bijvoorbeeld `"768x512"`. Niet samen met `width`/`height` |
| `width`, `height` | int | | 64 tot 2048, deelbaar door 8 |
| `steps` | int | | Aantal stappen, 1 tot 100 |
| `seed` | int | | 0 of hoger. Dezelfde seed geeft op dezelfde node hetzelfde beeld |
| `guidance_scale` | float | | 0 tot 50 |
| `negative_prompt` | string | | Maximaal 4000 tekens |
| `image_loras` | lijst | | Maximaal 3 items: `{"path": "<lora-id>", "scale": 1.0}`. `scale` van 0 tot 4, standaard 1 |
| `response_format` | string | | Alleen `"b64_json"`. Een URL kan niet, want de server bewaart geen beelden |

- **Niet ingevuld:** een veld dat je weglaat, krijgt de standaardwaarde van het model. SD 1.5 maakt
  bijvoorbeeld standaard 512x512, SDXL 1024x1024.
- **Niet elk model kent elk veld.** Stuur je een veld mee dat het model niet kent, dan krijg je
  `400 unsupported_param`.
- **Model:** dit moet een repo in diffusers-format zijn, met `model_index.json` en gewichten in
  `.safetensors`. Andere repo's geven `400 model_unsupported`.
- **LoRA:** `path` is het `id` dat je terugkreeg bij [`POST /v1/loras`](#post-v1loras). De LoRA moet
  bij het basismodel horen, anders krijg je `422 lora_incompatible`, zie [LoRA's](#loras).

#### Antwoord 200

```json
{
  "id": "5f0c...",
  "created": 1793000000,
  "model": "stable-diffusion-v1-5/stable-diffusion-v1-5",
  "object": "list",
  "data": [{"index": 0, "b64_json": "iVBORw0KGgo..."}]
}
```

`b64_json` is een PNG in base64. Bij `n` groter dan 1 staan er meer items in `data`.

Duurt het langer dan 30 seconden, dan krijg je eerst `202`, zie [Lange taken](#lange-taken-200-of-202).

**OpenAI-SDK:** werkt met `OpenAI(base_url=f"{node}/v1", api_key=API_KEY)` en
`client.images.generate(model=..., prompt=..., extra_body={"seed": 42, "image_loras": [...]})`.
De SDK kent geen `202`: bij een lange taak is `data` leeg en moet je zelf de GET doen.

#### Mogelijke fouten

`invalid_request`, `unsupported_param`, `model_not_found`, `model_gated`, `model_unsupported`,
`model_download_failed`, `model_load_failed`, `lora_not_found`, `lora_incompatible`, `queue_full`,
`gpu_out_of_memory`, `disk_full`, `generation_failed`. Zie [Fouten](#fouten).

---

### GET /v1/images/generations/{id}

Geeft de stand of het resultaat van een taak die eerder `202` gaf. Dat kan een beeld zijn of een
`unload`. Elke keer dat je dit opvraagt, telt de taak als "nog nodig".

- **`202`:** nog bezig, met `status` en `queue_position`, zie [Lange taken](#lange-taken-200-of-202).
- **`200`:** klaar. Het antwoord is hetzelfde als bij de oorspronkelijke aanvraag.
- **Fout:** als de taak mislukte, krijg je hier de fout, met de status die erbij hoort.
- **`404 job_not_found`:** het `id` is onbekend, verlopen, overgeslagen of de server is herstart.
  Stuur de aanvraag opnieuw.

---

### POST /v1/loras

Uploadt een LoRA naar deze node. De backend stuurt het bestand zelf, dus de node hoeft de backend
niet te kunnen bereiken.

```bash
curl https://node1.example.nl/v1/loras \
  -H "Authorization: Bearer $API_KEY" --data-binary @student_lora.safetensors
```

- **Body:** het bestand zelf, dus geen JSON of multipart. De header `Content-Length` is verplicht.
- **Formaat:** alleen `.safetensors`, maximaal 1 GB. Bijvoorbeeld de uitvoer van `ai-toolkit`.
- **Opslag:** alleen in het geheugen, de langst niet gebruikte gaat eerst weg als het vol is. Zie
  [LoRA's](#loras).

#### Antwoord 200

```json
{"id": "5420b14c...f06b65", "object": "lora", "bytes": 37867048}
```

`id` is de SHA-256 van het bestand. Je kunt die dus ook zelf uitrekenen, en hetzelfde bestand twee
keer uploaden geeft hetzelfde `id`.

Past een upload zelfs niet als alle andere LoRA's weg zouden zijn, dan krijg je `507 disk_full` en
blijft de rest staan.

#### Mogelijke fouten

| Code | Status | Wanneer |
|---|---|---|
| `length_required` | 411 | Geen `Content-Length` |
| `lora_too_large` | 413 | Groter dan 1 GB |
| `invalid_lora` | 400, 422 | Geen geldig of een leeg safetensors-bestand, of de upload is afgebroken |
| `disk_full` | 507 | Past niet in het geheugen van deze node |

---

### DELETE /v1/loras/{id}

Verwijdert een LoRA van deze node. Roep dit aan op **elke** node als een student zijn LoRA verwijdert.

```json
{"id": "5420b14c...f06b65", "object": "lora", "deleted": true}
```

`deleted` is `false` als de LoRA er al niet meer was. Je kunt dit dus veilig herhalen. Een `id` dat
geen 64 hexadecimale tekens is, geeft `400 invalid_request`.

---

### GET /v1/models

Toont de modellen die **volledig** gedownload zijn op deze node, net als `ollama list`. Een download
die halverwege mislukte, staat er niet in.

```json
{
  "object": "list",
  "data": [
    {"id": "stable-diffusion-v1-5/stable-diffusion-v1-5", "object": "model", "size_mb": 5228, "loaded": true}
  ]
}
```

`loaded` is `true` voor het model dat nu op de GPU staat.

---

### GET /v1/status

De stand van de node. Hiermee kiest de backend een node.

```json
{
  "state": "generating",
  "loaded_model": "stable-diffusion-v1-5/stable-diffusion-v1-5",
  "offload": "none",
  "queue": ["stable-diffusion-v1-5/stable-diffusion-v1-5", null],
  "loras": ["5420b14c...f06b65"],
  "gpu": {"name": "AMD Radeon RX 7800 XT", "vram_total_mb": 16341, "vram_used_mb": 4585}
}
```

| Veld | Betekenis |
|---|---|
| `state` | `idle`, of de `status` van de taak die nu loopt |
| `loaded_model` | Model op de GPU, of het model dat nu gedownload of geladen wordt. `null` als er niets staat |
| `offload` | `none` (snelst), `model` of `sequential` (traagst). `null` als er geen model staat |
| `queue` | Model per wachtende taak, in volgorde. De taak die nu loopt, staat er niet in. `null` is een `unload` |
| `loras` | LoRA-id's die op deze node staan |
| `gpu` | Naam en VRAM in MB. De velden zijn `null` als de driver ze niet geeft |

**Node kiezen:**
1. Het liefst een node waar het laatste model in `queue` al het gevraagde model is, of anders
   `loaded_model`. Kies daarbij de kortste `queue`.
2. Daarna een node waar het model in [`/v1/models`](#get-v1models) staat.
3. Een node die het model nog moet downloaden is lang bezig, dus die als laatste.

Staat de LoRA al in `loras`, dan scheelt dat een upload.

**`offload`:** past een model niet in het VRAM, dan schakelt de server zelf een stap verder. Het beeld
komt er dan wel, maar trager. Een node met `none` is dus sneller voor hetzelfde model.

---

### POST /v1/unload

Haalt het model van de GPU. Gebruik dit voordat je op dezelfde GPU gaat trainen.

1. Stuur zolang geen aanvragen meer naar die GPU.
2. Roep `POST /v1/unload` aan. Dit sluit achter in de wachtrij aan en geeft `200` of `202`, net als een
   beeld. Een `202` volg je met [`GET /v1/images/generations/{id}`](#get-v1imagesgenerationsid).
3. Start de training pas na de `200`:

```json
{"id": "69e81bee...", "object": "unload", "status": "unloaded"}
```

De eerste beeldaanvraag daarna laadt het model gewoon weer.

---

### GET /health

Geeft aan of de server draait. Vraagt geen sleutel. Docker gebruikt dit als healthcheck.

```json
{"status": "ok"}
```

---

### Fouten

Altijd `{"error": {"message": "...", "type": "api_error", "code": "..."}}`. Kijk naar `code`, de
`message` is voor mensen. Na een fout blijft de server draaien en wordt de volgende taak gewoon
verwerkt.

| Code | Status | Betekenis | Wat te doen |
|---|---|---|---|
| `invalid_api_key` | 401 | Sleutel ontbreekt of klopt niet | Sleutel controleren |
| `invalid_request` | 400, 405 | Veld ontbreekt, is ongeldig of onbekend, of de methode klopt niet | Aanvraag aanpassen. `message` noemt het veld |
| `not_found` | 404 | Onbekend pad | Pad controleren |
| `unsupported_param` | 400 | Het model kent dit veld niet | Veld weglaten |
| `model_not_found` | 404 | Repo bestaat niet of is privé | Naam controleren |
| `model_gated` | 403 | Repo vraagt toestemming | Toegang vragen op Hugging Face en `HF_TOKEN` zetten |
| `model_unsupported` | 400 | Geen diffusers-repo met safetensors, of geen tekst-naar-beeld | Ander model kiezen |
| `model_download_failed` | 502 | Download mislukt | Opnieuw proberen, de download gaat verder waar hij was |
| `model_load_failed` | 502 | Model laadt niet | Serverlog bekijken |
| `lora_not_found` | 404 | LoRA staat niet op deze node | Opnieuw uploaden en de aanvraag nog eens sturen |
| `lora_incompatible` | 422 | LoRA hoort bij een ander basismodel | Juiste LoRA of model kiezen |
| `invalid_lora` | 400, 422 | Geen geldig safetensors-bestand | Bestand controleren |
| `lora_too_large` | 413 | LoRA groter dan 1 GB | Kleinere LoRA |
| `length_required` | 411 | Upload zonder `Content-Length` | Header meesturen |
| `job_not_found` | 404 | Taak onbekend, verlopen of overgeslagen | Aanvraag opnieuw sturen |
| `queue_full` | 503 | 32 taken wachten al | Andere node, of wachten volgens `Retry-After` |
| `gpu_out_of_memory` | 503 | Past niet op deze GPU, ook niet met offload | Kleiner formaat, minder `n`, of een andere node |
| `disk_full` | 507 | Schijf of LoRA-geheugen vol | Ruimte maken, zie [Schijfruimte](#schijfruimte) |
| `generation_failed` | 500 | Onverwachte fout | Serverlog bekijken |

## AMD op Windows

Getest met een RX 7800 XT op Windows 10 en Docker Desktop. In WSL hoef je niets te installeren: de image
bevat [librocdxg](https://github.com/ROCm/librocdxg). Je hebt een recente Adrenalin-driver nodig en een
kaart van [AMD's WSL-lijst](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/wsl/wsl_compatibility.html).

```bash
# in .env: COMPOSE_FILE=compose.amd.yaml en COMPOSE_PROFILES=wsl
docker compose up -d
docker compose exec inference-wsl python3 -c \
  "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

**In Git Bash:** zet eerst `export MSYS_NO_PATHCONV=1`, anders verminkt die de paden.

**Om te testen, niet voor productie.** Gebruik een klein model dat ruim op de kaart past, zoals
`stable-diffusion-v1-5/stable-diffusion-v1-5`. Daarmee duurt een beeld van 512x512 op een RX 7800 XT
2 tot 4 seconden (2,3 s gemeten op 2026-11-30). De eerste keer duurt het ongeveer 4 minuten door de download.

**Backend op dezelfde machine:** die gebruikt poort 8000 al. Zet dan `PORT=8001` in `.env`, start met
`docker compose up -d` en zet in de backend `INFERENCE_PORT=8001`.

- **Te groot model:** FLUX.2 klein 4B (ongeveer 16 GB) past niet helemaal op 16 GB. Dan moet er per
  beeld gekopieerd worden, en via WSL gaat dat met maar 0,13 GB/s, dus duurt een beeld ongeveer 110
  seconden.
- **Eerste keer per beeldformaat:** AMD bouwt dan zijn rekenkernels op, wat 1 tot 3 minuten kost. Ze
  blijven bewaard op het volume, dus na een herstart kost hetzelfde formaat geen extra tijd meer.
- **Schijfruimte:** de image is 46 GB en staat op de schijf van Docker Desktop, samen met de modellen.
- **Geheugenzuinige attention:** `compose.amd.yaml` zet `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`.
  Zonder die instelling vraagt één beeld 8 tot 16 GB extra en krijg je `gpu_out_of_memory`.

## Op een gehuurde GPU (Leafcloud)

Dezelfde image draait op een gehuurde GPU in Nederland, bijvoorbeeld een NVIDIA A30 (24 GB) bij
Leafcloud in Amsterdam. Je krijgt een Ubuntu-VM met SSH.

1. Installeer Docker en de NVIDIA-container-toolkit. Controleer met `nvidia-smi`.
2. Zet je proxy of tunnel ervoor, zie [SSL](#ssl-via-een-proxy). Open geen poorten naar internet.
3. Start met `compose.nvidia.yaml`.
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
python tests/e2e_check.py --url http://localhost:8000 --key "$API_KEY" \
  --lora my_lora.safetensors --lora-prompt "<triggerwoord> een prompt die de LoRA laat zien" \
  --model2 hf-internal-testing/tiny-sdxl-pipe
```

Standaard test het met SD 1.5. Geef `--model` mee voor een ander model, en dan ook een LoRA voor dat
model.

Bekijk de LoRA-beelden ook zelf: "het beeld is anders" zegt niet dat de stijl klopt. Een LoRA werkt vaak
alleen goed met het triggerwoord en de woorden waarmee hij getraind is.
