# Deploying ASHAA to AWS EC2 (free-plan credits, Docker Compose, Caddy)

Target: one `t4g.small` (ARM, 2 GB RAM) running Qdrant + API + web gateway + Caddy. Roughly $10-18/month while
running 24/7 (compute + 30 GB disk + public IPv4); less if you stop it when you are not demoing.
Prices are approximate - confirm in the AWS console and calculator.

```
Internet -> Caddy (80/443, auto HTTPS) -> web gateway (:8080) -> API (:8000) -> Qdrant (:6333)
```

Only Caddy is exposed. Qdrant listens on the server's loopback only (for snapshot restore over SSH).

---

## 1. On your PC: snapshot the vector index (re-embedding would cost OpenAI money)

Only `medical_knowledge_base` is used by the app. Skip `medical_knowledge_base_hybrid_lab` (evaluation experiment).
Qdrant must be running locally.

```powershell
curl.exe -X POST http://127.0.0.1:6333/collections/medical_knowledge_base/snapshots
```

The response contains a `"name"`. Download it:

```powershell
curl.exe -o medical_kb.snapshot http://127.0.0.1:6333/collections/medical_knowledge_base/snapshots/<name-from-response>
curl.exe http://127.0.0.1:6333/collections/medical_knowledge_base
```

Note the `points_count` from the last command - you will compare it after the restore. Keep `medical_kb.snapshot`
somewhere safe (do NOT commit it; `*.snapshot` is not needed in git).

## 2. AWS account guardrails (do this before launching anything)

1. Enable MFA on the root user. Use an IAM user for daily work.
2. Billing -> Budgets: a **$15 monthly cost budget** with alerts at 50%, 80%, 100% (actual) and a forecast alert.
   Optionally attach a budget action that stops the EC2 instance at 100%.
3. Turn on Cost Anomaly Detection (free). Add a calendar reminder for the end of your 6 months.
4. In the OpenAI dashboard, create a **separate project + service-account key** with a hard monthly limit
   (e.g. $10). `ASHAA_BUDGET_USD` (below) is the app-level cap, kept lower than that.
5. Pick one region and stay in it.

## 3. Launch the instance

- AMI: Ubuntu 24.04 LTS (arm64). Type: `t4g.small` (if the free plan does not allow it, use `t3.small` - nothing
  else changes). Storage: 30 GB gp3. No detailed monitoring.
- Key pair: create an ed25519 pair, download the `.pem`.
- Security group: **22 from your IP only**, 80 and 443 from anywhere. Nothing else (never 6333 or 8000).
- Allocate an **Elastic IP** and associate it with the instance (keeps the address stable across stop/start; the
  public-IPv4 hourly charge applies either way).

## 4. Free domain name with DuckDNS

1. Sign in at https://www.duckdns.org (GitHub/Google), create a subdomain such as `ashaa-health-assistant`.
2. Set its IP to your Elastic IP and save. Your site will be `https://ashaa-health-assistant.duckdns.org`.
3. Wait until it resolves before starting Caddy: `nslookup ashaa-health-assistant.duckdns.org` should show your IP.
   (Starting Caddy before DNS is right can trigger Let's Encrypt rate limits.)

## 5. Prepare the server

```bash
ssh -i asha.pem ubuntu@<elastic-ip>

# Docker
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker $USER
exit   # log in again so the group applies
```

```bash
ssh -i asha.pem ubuntu@<elastic-ip>

# 2 GB swap: the safety net for a 2 GB machine
sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile
sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
free -h
```

### Clone the private repo with a read-only deploy key

```bash
ssh-keygen -t ed25519 -f ~/.ssh/ashaa_deploy -N ""
cat ~/.ssh/ashaa_deploy.pub
```

Copy the printed public key into GitHub: repo -> Settings -> Deploy keys -> Add (leave "Allow write access" OFF).

```bash
GIT_SSH_COMMAND="ssh -i ~/.ssh/ashaa_deploy -o StrictHostKeyChecking=accept-new" \
  git clone git@github.com:aishvihere/ashaa-health-assistant.git
cd ashaa-health-assistant
git config core.sshCommand "ssh -i ~/.ssh/ashaa_deploy"
```

## 6. Create the server `.env`

```bash
cp .env.prod.example .env
nano .env        # fill in the blanks, Ctrl+O, Enter, Ctrl+X
chmod 600 .env
```

Fill in:

| Variable | Value |
|---|---|
| `SITE_ADDRESS` | your DuckDNS name, e.g. `ashaa-health-assistant.duckdns.org` |
| `OPENAI_API_KEY` | the service-account key (type it here, never in chat or git) |
| `ASHAA_API_KEY` | `python3 -c "import secrets; print(secrets.token_urlsafe(32))"` |
| `ASHAA_BUDGET_USD` | e.g. `5` (below the OpenAI hard limit) |

`git status` must NOT list `.env`.

## 7. Start Qdrant, restore the snapshot

```bash
docker compose up -d qdrant
```

From your PC, copy the snapshot up:

```powershell
scp -i asha.pem medical_kb.snapshot ubuntu@<elastic-ip>:~/
```

On the server, restore it into a new collection:

```bash
curl -X POST "http://127.0.0.1:6333/collections/medical_knowledge_base/snapshots/upload?priority=snapshot" \
  -H "Content-Type: multipart/form-data" -F "snapshot=@$HOME/medical_kb.snapshot"

curl http://127.0.0.1:6333/collections/medical_knowledge_base
```

Check `points_count` matches your local number. If the upload complains the collection does not exist, create it
first and retry:

```bash
curl -X PUT http://127.0.0.1:6333/collections/medical_knowledge_base \
  -H "Content-Type: application/json" \
  -d '{"vectors": {"size": 1536, "distance": "Cosine"}}'
```

Optional, if memory is tight (keeps vectors on disk, memory-mapped, instead of in RAM; slightly slower):

```bash
curl -X PATCH http://127.0.0.1:6333/collections/medical_knowledge_base \
  -H "Content-Type: application/json" -d '{"vectors": {"": {"on_disk": true}}}'
```

## 8. Start everything

```bash
docker compose up -d --build
docker compose ps
docker compose logs -f --tail=50
```

The first build takes several minutes on a small box (swap must be on). If the build is killed (out of memory), run
`docker compose build api` alone, then `docker compose up -d`.

## 9. Verify

- `https://<your-name>.duckdns.org` loads with a valid certificate and the chat shows "Live".
- Ask a real question and check that the answer cites sources.
- Upload one lab report (confirms Tesseract + Presidio work in the container).
- `docker stats --no-stream` and `free -h`: watch memory and swap under a few questions.
- The tests and eval scripts are not in the image. Run them on your PC against your local stack, and use the live
  site for manual checks of the deployed copy.
- Confirm port 6333 and 8000 are unreachable from the internet: `curl -m 5 http://<elastic-ip>:6333` should time out.

## 10. Keep the cost down

- **Stop the instance** when you are not demoing (console -> Instance state -> Stop, or `aws ec2 stop-instances`).
  Compute billing stops; disk and Elastic IP still bill. Containers come back by themselves on start
  (`restart: unless-stopped` + Docker starts on boot).
- Optionally schedule stop/start with EventBridge Scheduler (target: `aws-sdk:ec2:stopInstances` / `startInstances`).
- Keep one EBS snapshot (after everything works) and delete older ones. Keep `medical_kb.snapshot` on your PC.
- Check Billing weekly for the first month. Do NOT click "upgrade to paid plan" unless you decide to.

## 11. Updating the app later

On your PC: commit and push. On the server:

```bash
cd ~/ashaa-health-assistant
git pull
docker compose up -d --build
```

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| Caddy cannot get a certificate | DNS does not point at the server yet, or port 80/443 closed in the security group |
| Site loads but chat says Offline | `docker compose logs api` - usually a missing `OPENAI_API_KEY` or `ASHAA_API_KEY` in `.env` |
| `api` keeps restarting | `docker compose logs api` - check `.env` values, then memory (`docker stats`) |
| Answers always "I don't have sufficient information" | Qdrant collection empty or missing - recheck `points_count` (step 7) |
| Build killed / `Killed` in the log | Out of memory - confirm swap is on (`free -h`), build the api alone |
| Only lab-report uploads fail | Tesseract/Presidio: `docker compose logs api` during an upload |

## Ending the 6 months

Export what you need (Qdrant snapshot, `app_data` volume if you care about history), then either move to Oracle
Cloud Always Free (same Compose stack) or terminate the instance, release the Elastic IP and delete snapshots so
nothing keeps billing.
