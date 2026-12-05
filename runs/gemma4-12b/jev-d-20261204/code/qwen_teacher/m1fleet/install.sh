#!/bin/bash
# Install the M1 systemd units on a box (idempotent). Run as ubuntu with sudo. Code is pulled from S3 at every service start.
set -eu
B=atra-m1-teacher-<aws-account>
~/vv/bin/python -c "import boto3" 2>/dev/null || ~/vv/bin/pip install -q boto3
mkdir -p ~/m1 ~/out ~/gs
cat > ~/m1/pull_code.sh <<EOS
#!/bin/bash
# pull the current code bundle from S3 with the instance role (fallback: keep the local copy)
cd ~ && ~/vv/bin/python -c "import boto3; boto3.client('s3', region_name='ap-northeast-1').download_file('$B', 'code/m1full_code.tgz', '/home/ubuntu/m1/code.tgz')" \
  && tar xzf ~/m1/code.tgz -C ~ 2>/dev/null; exit 0
EOS
chmod +x ~/m1/pull_code.sh
sudo tee /etc/systemd/system/m1vllm.service > /dev/null <<EOS
[Unit]
Description=M1 teacher vLLM (Qwen3.8-27B INT4)
After=network-online.target
[Service]
User=ubuntu
Environment=FOREGROUND=1 MODEL=/home/ubuntu/int4 PREFIX_CACHE=1 MAX_SEQS=128 MAX_BATCHED=8192 HOME=/home/ubuntu
ExecStartPre=/home/ubuntu/m1/pull_code.sh
ExecStart=/bin/bash /home/ubuntu/gs/train/qwen_teacher/serve.sh
StandardOutput=append:/home/ubuntu/vllm.log
StandardError=append:/home/ubuntu/vllm.log
Restart=always
RestartSec=20
[Install]
WantedBy=multi-user.target
EOS
sudo tee /etc/systemd/system/m1worker.service > /dev/null <<EOS
[Unit]
Description=M1 teacher shard worker
After=m1vllm.service
Wants=m1vllm.service
[Service]
User=ubuntu
Environment=HOME=/home/ubuntu PYTHONUNBUFFERED=1
ExecStartPre=/home/ubuntu/m1/pull_code.sh
ExecStart=/home/ubuntu/vv/bin/python /home/ubuntu/gs/train/qwen_teacher/m1fleet/worker.py
StandardOutput=append:/home/ubuntu/m1/worker.log
StandardError=append:/home/ubuntu/m1/worker.log
Restart=always
RestartSec=30
[Install]
WantedBy=multi-user.target
EOS
sudo tee /etc/systemd/system/m1coord.service > /dev/null <<EOS
[Unit]
Description=M1 fleet coordinator (one pass)
[Service]
Type=oneshot
User=ubuntu
Environment=HOME=/home/ubuntu
ExecStart=/home/ubuntu/vv/bin/python /home/ubuntu/gs/train/qwen_teacher/m1fleet/coord.py
StandardOutput=append:/home/ubuntu/m1/coord.log
StandardError=append:/home/ubuntu/m1/coord.log
EOS
sudo tee /etc/systemd/system/m1coord.timer > /dev/null <<EOS
[Unit]
Description=M1 coordinator every 5 min
[Timer]
OnBootSec=3min
OnUnitActiveSec=5min
[Install]
WantedBy=timers.target
EOS
sudo systemctl daemon-reload
sudo systemctl enable m1vllm.service m1worker.service m1coord.timer
echo INSTALLED
