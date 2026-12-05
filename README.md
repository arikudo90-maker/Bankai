# Kode Agent

Agent coding otonom untuk terminal, bergaya Claude Code, dengan **budget token tanpa batas**.
Dukung **Anthropic** dan **semua endpoint OpenAI-compatible** (OpenAI, OpenRouter, DeepSeek,
Groq, Ollama/LM Studio lokal, vLLM, dsb). Ditulis murni Python standard library — tanpa
dependency eksternal.

```
› perbaiki bug login dan pastikan semua test lulus
● read_file src/auth.py
  ⎿ src/auth.py (142 baris)
● edit_file src/auth.py
  ⎿ edited src/auth.py (+4 -2)
    @@ -88,7 +88,9 @@
    -    if token.expired:
    +    if token is None or token.expired:
● run_command pytest -q
  ⎿ exit 0 (2.1s)
    │ 12 passed in 1.8s
● finish selesai
```

---

## Fitur inti

- **Budget token unlimited**: tidak ada batas token yang memaksa agent berhenti. Saat konteks
  mendekati penuh, transkrip lama diringkas otomatis menjadi *handoff note*
  (`[CONTEXT COMPACTION]`), transkrip lengkap tetap tersimpan di disk.
- **Loop otonom sampai tuntas**: agent terus memanggil tool sampai task selesai (`finish`)
  atau Anda menghentikannya. Ada deteksi loop (tool+output identik berulang) dan nudge untuk
  respons kosong.
- **Streaming** token + spinner, output tool, dan **diff berwarna**.
- **9 tool**: `read_file`, `write_file`, `edit_file`, `list_dir`, `glob`, `grep`,
  `run_command`, `todo_write`, `finish`.
- **Sistem izin 3 mode**: `ask`, `auto`, `yolo` — dengan deteksi perintah berbahaya.
- **Sesi persisten & resume** (`--resume last`), log JSONL di `.kode/sessions/`.
- **Multi-provider**: ganti provider/model lewat flag, env, atau file config.
- **Mode demo offline** tanpa API key untuk mencoba alur agent.

---

## Quick start

Butuh Python 3.10+.

```bash
# 1) Coba tanpa API key:
python -m kode --demo

# 2) Pakai Anthropic (Claude):
export ANTHROPIC_API_KEY=sk-ant-...
python -m kode "buat REST API sederhana dengan Flask dan test-nya"

# 3) Pakai OpenAI-compatible apa pun:
export OPENAI_API_KEY=sk-...
python -m kode --provider openai --model gpt-4.1

# 4) Model lokal (Ollama), tanpa API key:
ollama pull qwen2.5-coder:7b
python -m kode --provider ollama --model qwen2.5-coder:7b

# 5) Headless (cocok untuk CI/script), selesai lalu keluar:
python -m kode -p "jalankan test dan perbaiki yang gagal" --yes

# 6) Lanjutkan sesi terakhir:
python -m kode --resume last
```

Di Windows, bisa juga pakai `kode.cmd`; di bash `./kode.sh`.
Opsional install sebagai perintah global: `pip install -e .` lalu `kode`.

Mode pemakaian:

| Perintah | Perilaku |
| --- | --- |
| `kode` | REPL interaktif |
| `kode "task"` | jalankan task, lalu masuk REPL |
| `kode -p "task"` | headless: jalankan sampai selesai, lalu keluar |
| `echo "task" \| kode` | task dari stdin, jalan lalu keluar |
| `kode --demo` | demo offline sekali jalan |

---

## Provider & API key

Preset yang tersedia: `anthropic`, `openai`, `openrouter`, `deepseek`, `groq`, `ollama`,
`lmstudio`, `custom`.

| Provider | Env API key | Model default |
| --- | --- | --- |
| anthropic | `ANTHROPIC_API_KEY` | `claude-sonnet-4-5` |
| openai | `OPENAI_API_KEY` | `gpt-4.1` |
| openrouter | `OPENROUTER_API_KEY` | `anthropic/claude-sonnet-4` |
| deepseek | `DEEPSEEK_API_KEY` | `deepseek-chat` |
| groq | `GROQ_API_KEY` | `llama-3.3-70b-versatile` |
| ollama | _(tidak perlu)_ | `qwen2.5-coder:7b` |
| lmstudio | _(tidak perlu)_ | `local-model` |
| custom | `KODE_API_KEY` | _(isi sendiri)_ |

Endpoint OpenAI-compatible lain (vLLM, Together, Fireworks, dll):

```bash
export KODE_API_KEY=xxx
python -m kode --provider custom \
  --base-url https://api.contoh.com/v1 --model nama-model \
  --context-window 128000
```

Cek konfigurasi tanpa memanggil API: `python -m kode --doctor`.

---

## Konfigurasi

Urutan prioritas: **CLI flag → env → `.kode/config.json` (project) → `~/.kode/config.json` → preset**.

Contoh `.kode/config.json`:

```json
{
  "provider": "openrouter",
  "model": "anthropic/claude-sonnet-4",
  "approval": "auto",
  "context_window": 200000,
  "max_output_tokens": 8192,
  "compact_at": 0.72,
  "keep_tail": 8,
  "shell_timeout": 120,
  "max_turns": 0
}
```

Env yang didukung: `KODE_PROVIDER`, `KODE_MODEL`, `KODE_BASE_URL`, `KODE_API_KEY`,
`KODE_APPROVAL`, `KODE_CONTEXT_WINDOW`.

---

## Apa arti "token unlimited"?

Tidak ada anggaran token yang membuat agent berhenti di tengah jalan:

1. Setiap turn, agent mengestimasi ukuran konteks (prompt + pesan + output tool).
2. Jika melewati `compact_at × context_window` (default 72%), transkrip lama diringkas oleh
   model menjadi catatan handoff padat (goal, yang sudah selesai, file, error, next steps).
3. Pesan awal (goal) + catatan handoff + beberapa pesan terakhir dipertahankan; transkrip
   lengkap tetap tersimpan di `.kode/sessions/*.jsonl`.
4. Jika provider tetap menolak karena konteks penuh (`context overflow`), agent memaksa
   compaction lalu mencoba lagi; sebagai fallback terakhir, output tool lama dipangkas.
5. Loop berlanjut sampai model memanggil `finish`, memberi jawaban final, atau Anda
   menekan Ctrl+C.

Jadi batasnya adalah **konteks per request** dan **biaya API provider** — bukan jumlah token
total pekerjaan. Atur biaya lewat `--max-turns`, mode approval, dan pilihan model.

---

## Approval & keamanan

| Mode | File edit | `run_command` aman | `run_command` berbahaya |
| --- | --- | --- | --- |
| `ask` (default) | tanya | tanya | tanya |
| `auto` | otomatis | otomatis | tanya |
| `yolo` | otomatis | otomatis | otomatis |

- Perintah berbahaya (mis. `rm -rf`, `del /s`, `git reset --hard`, `git push --force`,
  `curl | sh`, `format`, `shutdown`) selalu ditanya di mode `auto`; ditolak bila tidak ada
  terminal interaktif.
- Semua path dibatasi ke workspace; akses keluar hanya lewat `--allow-outside`.
- `run_command` non-interaktif, dengan timeout (default 120s, maks 600s).
- Mode `yolo` setara `--dangerously-skip-permissions`: gunakan hanya di sandbox/VM.

---

## Perintah REPL

```
/help            bantuan
/status          provider, konteks, token, sesi
/compact         paksa ringkas konteks sekarang
/todos           tampilkan rencana task
/model [nama]    lihat / ganti model
/approval [mode] lihat / ganti mode izin (ask|auto|yolo)
/sessions        daftar sesi tersimpan
/resume [id|last] lanjutkan sesi
/clear           hapus riwayat percakapan aktif
/quit            keluar
```

Ctrl+C saat agent bekerja menghentikan turn (konteks tetap tersimpan); kirim `lanjutkan`
untuk meneruskan.

---

## Struktur proyek

```
kode/
  cli.py            # argumen, REPL, approval, sesi, demo
  agent.py          # loop otonom, deteksi loop, integrasi compaction
  compactor.py      # estimasi token + ringkasan handoff
  config.py         # preset provider + config berlapis
  session.py        # transkrip JSONL & resume
  ui.py             # streaming, spinner, warna, diff
  providers/        # base HTTP/SSE, OpenAI-compatible, Anthropic, fake/demo
  tools/            # fs, shell, todo/finish
tests/
  test_agent.py     # tools, converter, loop, compaction, sesi, command REPL
  test_http.py      # HTTP + SSE nyata (server lokal) & agent end-to-end
```

## Test

```bash
python -m unittest discover -s tests -v
```

29 test offline, mencakup: tool filesystem/shell, guard path, konversi & parsing SSE kedua
provider lewat HTTP sungguhan (server lokal), loop agent end-to-end, loop detector,
compaction (termasuk fallback), sesi/resume, dan kebijakan approval.

## Batasan

- Provider/model **harus mendukung tool calling**. Model lokal kecil (≤7B) kadang gagal
  memanggil tool dengan format benar; gunakan model coder yang lebih besar bila perlu.
- Belum ada web search/browser, subagent, atau MCP client bawaan — fokus pada tool inti
  yang andal. `kode/providers/` dan `kode/tools/` mudah ditambah.
- "Unlimited" berarti tanpa plafon buatan; biaya dan limit rate/provider tetap berlaku.
