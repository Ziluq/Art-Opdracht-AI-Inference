# API

De HTTP-API van de inference server: beelden maken, LoRA's beheren en de status van een node
opvragen. De vorm lijkt op die van OpenAI (`/v1/images/generations`). Daarbovenop komen de extra
velden van Together, zoals `image_loras`.

Eén server hoort bij één GPU en doet één taak tegelijk. Aanvragen wachten in een wachtrij en worden
op volgorde afgehandeld.

## Overzicht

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

## Algemeen

- **Adres:** `https://<node>:8000`. Zonder TLS (`ALLOW_HTTP=1`) is het `http://`, maar gebruik dat
  alleen om lokaal te testen.
- **Sleutel:** elk endpoint behalve `/health` vraagt `Authorization: Bearer <API_KEY>`. Zonder of met
  een verkeerde sleutel krijg je `401 invalid_api_key`.
- **JSON:** in de requests en de antwoorden, behalve bij het uploaden van een LoRA.
- **Onbekende velden geven een fout.** Een typfout zoals `image_lora` levert dus geen beeld zonder
  LoRA op, maar `400 invalid_request`.
- **Fouten hebben altijd deze vorm**, zie [Fouten](#fouten):

  ```json
  {"error": {"message": "...", "type": "api_error", "code": "queue_full"}}
  ```

## Lange taken: 200 of 202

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

node = "https://node1:8000"
auth = {"Authorization": f"Bearer {API_KEY}"}
body = {"model": "stable-diffusion-v1-5/stable-diffusion-v1-5", "prompt": "a red cat", "size": "512x512"}

r = requests.post(f"{node}/v1/images/generations", json=body, headers=auth, verify="cert.pem")
while r.status_code == 202:
    time.sleep(2)
    r = requests.get(f"{node}/v1/images/generations/{r.json()['id']}", headers=auth, verify="cert.pem")
r.raise_for_status()
png = base64.b64decode(r.json()["data"][0]["b64_json"])
```

---

## POST /v1/images/generations

Maakt één of meer beelden.

```bash
curl https://node1:8000/v1/images/generations --cacert cert.pem \
  -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json" \
  -d '{"model": "stable-diffusion-v1-5/stable-diffusion-v1-5", "prompt": "a red cat", "size": "512x512", "seed": 42}'
```

### Velden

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
  bij het basismodel horen, anders krijg je `422 lora_incompatible`. Na elke taak haalt de server de
  LoRA weer van het model af, dus hij komt nooit in het beeld van een andere aanvraag terecht.

### Antwoord 200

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

### Mogelijke fouten

`invalid_request`, `unsupported_param`, `model_not_found`, `model_gated`, `model_unsupported`,
`model_download_failed`, `model_load_failed`, `lora_not_found`, `lora_incompatible`, `queue_full`,
`gpu_out_of_memory`, `disk_full`, `generation_failed`. Zie [Fouten](#fouten).

---

## GET /v1/images/generations/{id}

Geeft de stand of het resultaat van een taak die eerder `202` gaf. Dat kan een beeld zijn of een
`unload`. Elke keer dat je dit opvraagt, telt de taak als "nog nodig".

- **`202`:** nog bezig, met `status` en `queue_position`, zie [Lange taken](#lange-taken-200-of-202).
- **`200`:** klaar. Het antwoord is hetzelfde als bij de oorspronkelijke aanvraag.
- **Fout:** als de taak mislukte, krijg je hier de fout, met de status die erbij hoort.
- **`404 job_not_found`:** het `id` is onbekend, verlopen, overgeslagen of de server is herstart.
  Stuur de aanvraag opnieuw.

---

## POST /v1/loras

Uploadt een LoRA naar deze node. De backend stuurt het bestand zelf, dus de node hoeft de backend
niet te kunnen bereiken.

```bash
curl https://node1:8000/v1/loras --cacert cert.pem \
  -H "Authorization: Bearer $API_KEY" --data-binary @student_lora.safetensors
```

- **Body:** het bestand zelf, dus geen JSON of multipart. De header `Content-Length` is verplicht.
- **Formaat:** alleen `.safetensors`, maximaal 1 GB. Bijvoorbeeld de uitvoer van `ai-toolkit`.

### Antwoord 200

```json
{"id": "5420b14c...f06b65", "object": "lora", "bytes": 37867048}
```

`id` is de SHA-256 van het bestand. Je kunt die dus ook zelf uitrekenen, en hetzelfde bestand twee
keer uploaden geeft hetzelfde `id`.

### Opslag

- **Alleen in het geheugen:** de node bewaart LoRA's in een `tmpfs`, dus nooit op schijf. Na een
  herstart zijn ze weg.
- **Vol:** dan verdwijnt eerst de LoRA die het langst niet gebruikt is. Past een upload zelfs niet als
  alles weg zou zijn, dan krijg je `507 disk_full` en blijft de rest staan.
- **`404 lora_not_found`:** reken hierop bij een beeldaanvraag. Upload de LoRA dan opnieuw en stuur de
  aanvraag nog eens.

### Mogelijke fouten

| Code | Status | Wanneer |
|---|---|---|
| `length_required` | 411 | Geen `Content-Length` |
| `lora_too_large` | 413 | Groter dan 1 GB |
| `invalid_lora` | 400, 422 | Geen geldig of een leeg safetensors-bestand, of de upload is afgebroken |
| `disk_full` | 507 | Past niet in het geheugen van deze node |

---

## DELETE /v1/loras/{id}

Verwijdert een LoRA van deze node. Roep dit aan op **elke** node als een student zijn LoRA verwijdert.

```json
{"id": "5420b14c...f06b65", "object": "lora", "deleted": true}
```

`deleted` is `false` als de LoRA er al niet meer was. Je kunt dit dus veilig herhalen. Een `id` dat
geen 64 hexadecimale tekens is, geeft `400 invalid_request`.

---

## GET /v1/models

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

## GET /v1/status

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

## POST /v1/unload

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

## GET /health

Geeft aan of de server draait. Vraagt geen sleutel. Docker gebruikt dit als healthcheck.

```json
{"status": "ok"}
```

---

## Fouten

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
| `disk_full` | 507 | Schijf of LoRA-geheugen vol | Ruimte maken, zie de README |
| `generation_failed` | 500 | Onverwachte fout | Serverlog bekijken |
