# 🐳
# [2026] Hướng dẫn dùng docker để nộp bài cho Zalo AI Challenge 2026 - LifeMate - Agentic AI That Turns Your Voice Into Action

1. Giới thiệu (kèm Quy định & Lịch trình các vòng thi)
2. Cài đặt Docker trên Ubuntu
3. Cài đặt Nvidia Docker / Driver
4. Nộp bài cho Zalo AI Challange
5. Cấu trúc thư mục code
6. Bổ sung bắt buộc về Training Code & Tài liệu mô tả
7. Phụ lục: Cấu trúc viết Jupyter notebook để đo lường thời gian
8. Upload docker

---

## 1. Giới thiệu
Tài liệu này hướng dẫn các đội thi Zalo AI Challenge 2026 đóng gói và nộp giải pháp dưới dạng Docker Image, bao gồm đầy đủ mã nguồn inference, mô hình, mã nguồn và dữ liệu huấn luyện (Training Code & Data), cùng các tài liệu phục vụ kiểm chứng kết quả.

Docker Image phải được hoàn thiện và nộp trước khi công bố bộ private test. Quá trình inference phải hoạt động hoàn toàn offline để BTC có thể chạy lại, kiểm chứng và xác định kết quả cuối cùng.

### Quy định các vòng thi (Competition Rounds & Submission Timeline)

#### I. Public Test Round (October 26 – November 16)
- Participating teams build their own solutions, run them on the organizers’ public test set, and submit result files (JSONL) via the Submission section on the Zalo AI Challenge portal. Teams are allowed up to 5 submissions per day, and the quota will be reset at the end of each day. Scores and rankings will be displayed on the public leaderboard.
- On November 16, participating teams must submit their complete solutions, including training code, inference code, and data, in the form of a Docker package to the organizers via the “Solution Submission” form on the Zalo AI Challenge portal. Since the Docker file is usually quite large, teams should provide a checksum and a public Google Drive link so that the organizer can download it.  
Each team is allowed up to 2 submissions. The organizer will only evaluate the last submission. Submission deadline: 23:59 (GMT+7).

#### II. Private Test Round (November 20 – November 23) 
- At 9:00 AM on November 20, the organizer will release the private test set. Participating teams will run their submitted solutions on this set and submit the result files (JSONL) via the Submission section on the Zalo AI Challenge portal, with a deadline of 23:59 (GMT+7) on November 23. The private leaderboard will be displayed in chronological order (based on submission time). 

The organizer will evaluate the submitted solutions to verify results, review source code, and detect any cheating. The top 2 teams will be announced on December 2.

### Khái niệm Docker cơ bản

Docker là một nền tảng giúp người dùng đóng gói và chạy chương trình của mình trên các môi trường khác nhau một cách nhanh nhất dựa trên các container.

Docker Image là một dạng tập hợp các tệp của ứng dụng, được tạo ra bởi Docker engine. Nội dung của các Docker image sẽ không bị thay đổi khi di chuyển. Docker image được dùng để chạy các Docker container.

Docker Container là một dạng runtime của các Docker image, dùng để làm môi trường chạy ứng dụng.

Hướng dẫn chi tiết các bạn có thể tham khảo tại: https://docs.docker.com/get-started/

---

## 2. Cài đặt Docker trên Ubuntu
Đối với các hệ điều hành khác, tham khảo cách cài đặt tại đây https://docs.docker.com/install/overview/

1. Cài đặt docker
```bash
sudo apt-get install docker.io
```

2. Kiểm tra phiên bản docker
```bash
sudo docker --version
```

⚠️ Docker version 24.0.5, build ced0996

3. Chạy thử docker hello world
```bash
sudo docker run hello-world
```

Output:
```text
Hello from Docker!
This message shows that your installation appears to be working correctly.

To generate this message, Docker took the following steps:
 1. The Docker client contacted the Docker daemon.
 2. The Docker daemon pulled the "hello-world" image from the Docker Hub.
    (amd64)
 3. The Docker daemon created a new container from that image which runs the
    executable that produces the output you are currently reading.
 4. The Docker daemon streamed that output to the Docker client, which sent it
    to your terminal.

To try something more ambitious, you can run an Ubuntu container with:
 $ docker run -it ubuntu bash

Share images, automate workflows, and more with a free Docker ID:
 https://hub.docker.com/

For more examples and ideas, visit:
 https://docs.docker.com/get-started/
```

4. Một số câu lệnh phổ biến

Liệt kê các images hiện có
```bash
sudo docker images
```

Liệt kê các container hiện có
```bash
sudo docker ps -a
```
```text
CONTAINER ID   IMAGE         COMMAND     CREATED         STATUS                     PORTS   NAMES
1cef0b6d1f5a   hello-world   "/hello"    3 minutes ago   Exited (0) 3 minutes ago           nervous_poincare
```

---

## 3. Cài đặt Nvidia Docker / Driver
Để sử dụng đươc GPU trên docker, bạn cần cài đặt Nvidia docker.

Hướng dẫn cài đặt Nvidia docker tại đây: https://github.com/NVIDIA/nvidia-docker

Lưu ý: Để tránh lỗi khi chấm, các đội cần cài đặt các thư viện đồng bộ môi trường với server BTC:

* GPU: 1 × NVIDIA GeForce RTX 5090 (32 GB), CPU 16 nhân Intel(R) Xeon(R) Gold 6459C, RAM 64 GB
* Driver Version: 595.58.03
* CUDA Version: 13.2.0

Base image phải dùng CUDA không cao hơn 13.2 (driver của BTC chạy được các image CUDA 12.x và 13.x ≤ 13.2). Ví dụ nvidia docker image: nvidia/cuda:13.2.0-devel-ubuntu22.04.

---

## 4. Nộp bài cho Zalo AI Challange
Các bước cần thiết để tạo được một Docker Image
1. Tạo một docker container mới (hoặc sử dụng docker có sẵn).
2. Đưa model và source code đang có vào docker.
3. Install các packages và libraries cần thiết mà solution của bạn sử dụng để chạy.
4. Viết một file script tên predict.sh. File này chứa command các bước để chạy test. Nhận input từ /data và output ra /result/submission.jsonl (tuỳ theo format quy định của đề bài). Ngoài ra, xuất ra các thông số thời gian load model, thời gian predict ở stdout.
5. Nộp file predict predict_notebook.ipynb để đo thời gian inference (xem phụ lục)
6. Commit các thay đổi trong docker container
7. Save docker container thành 1 file image kèm checksum và nộp lên website cuộc thi.

---

## 5. Cấu trúc thư mục code
Ví dụ source code của bạn ở folder /mnt/zac2026/ với cấu trúc như sau.

📂
```text
|---- predict.py
|---- preprocessing.py
|---- saved_models
| |---- models.safetensors # model cần đc copy vào trong docker
|---- requirements.txt
|---- predict.sh
|---- start_jupyter.sh
|---- predict_notebook.ipynb # sử dụng để đánh giá thời gian, xem hướng dẫn viết notebook ở cuối
|---- training_code # chứa toàn bộ mã nguồn training và README.
| |---- README.md
```

*(Sơ đồ luồng: Thư mục chứa data privatetest -> Mount to /data -> Docker container chứa source code, model và file predict -> Lưu submission.jsonl -> Thư mục chứa kết quả)*

Dữ liệu input ( /data ). BTC mount thư mục chứa split private test vào /data, cùng cấu trúc với gói public test

📂
```text
/data/
└─ private_test/
      |---- private_test.jsonl              # input từng mẫu: id, audio, context, history
      |---- private_test_tools_catalog.json       # schema các tool
      |---- private_test_environment/<id>/state.json # KHÔNG được đọc trực tiếp, chỉ qua zaic_tools
      |---- audio/<id>/<id>.wav                 # yêu cầu cuối; <id>_u1.wav, <id>_u2.wav...: các lượt user trong history
      |---- zaic_tools/                   # thư viện chạy tool của private test
```

Sample predict.py tối thiểu:
```python
import json, sys, time
from pathlib import Path

ROOT = Path("/data")                                                                                           # thư mục chứa split
SPLIT = "private_test"
sys.path.insert(0, str(ROOT / SPLIT))                                                                          # zaic_tools của split, KHÔNG dùng bản đóng trong image
from zaic_tools import ToolEnv

def infer(item):
    t1 = time.perf_counter()                                                                                  # bắt đầu mẫu: trước khi đọc audio
    env = ToolEnv(SPLIT, item["id"], root=ROOT)                                                                # đúng một ToolEnv cho mỗi mẫu
    # ASR (ROOT / SPLIT / item["audio"]) -> LLM -> env.call(tool, arguments) -> LLM -> ...
    return env.get_tool_calls(), env.get_state_hash(), int((time.perf_counter() - t1) * 1000)

Path("/result").mkdir(parents=True, exist_ok=True)
with open(ROOT / SPLIT / f"{SPLIT}.jsonl", encoding="utf-8") as fin, \
     open("/result/submission.jsonl", "w", encoding="utf-8") as fout:
    for line in fin:
        item = json.loads(line)
        tool_calls, state_hash, ms = infer(item)
        fout.write(json.dumps({"id": item["id"], "tool_calls": tool_calls, "state_hash": state_hash, "time": ms},
                              ensure_ascii=False) + "\n")
```

### Các bước thực hiện:

1. Khởi động docker container và đặt tên container với name zac2026
```bash
docker run --gpus '"device=0"' --network host -it --name zac2026 nvidia/cuda:13.2.0-devel-ubuntu22.04 /bin/bash
```
Bạn bắt buộc phải sử dụng base image phải có CUDA 13.2 để tương tích với server chấm điểm của ban tổ chức.
Cờ --network host chỉ dùng lúc dựng image (cài package, chạy jupyter đo thời gian ở bước sau). Khi chấm, container không có mạng.

Lúc này trong container đang ở vị trí /
```text
root@zac2026:/# pwd
/
```

2. Kiểm tra container có sử dụng được GPU hay không bằng lệnh nvidia-smi
```bash
nvidia-smi
```
```text
root@zac2026:/# nvidia-smi
Fri Oct 30 06:37:32 2026
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 595.58.03              Driver Version: 595.58.03      CUDA Version: 13.2     |
|-----------------------------------+------------------------+----------------------------+
| GPU  Name            Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC       |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M.       |
|                                   |                        |               MIG M.       |
|===================================+========================+============================|
|   0  NVIDIA A30               On  |   00000000:30:00.0 Off |                          0 |
| N/A   53C    P0          165W / 165W|   15381MiB / 24576MiB  |     98%            Default |
|                                   |                        |                   Disabled |
+-----------------------------------+------------------------+----------------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI        PID   Type   Process name                              GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|  No running processes found                                                             |
+-----------------------------------------------------------------------------------------+
```

3. Mở một terminal mới, copy source code ở folder hiện tại vào trong container với cú pháp.
```bash
sudo docker cp [source_path] [container_name]:[destination_path]
sudo docker cp /mnt/zac2026/ zac2026:/code/
```
Lúc này Lúc này toàn bộ source code ở ngoài đã được copy vào trong container ở vị trí /code trong container. Mọi model (ASR, LLM, tokenizer…) phải nằm sẵn trong image, không tải từ HuggingFace lúc chạy.

```text
root@zac2026:/# ls
NGC-DL-CONTAINER-LICENSE boot cuda-keyring_1.1-1_all.deb etc lib lib64 media opt root sbin sys usr
bin                      code dev                        home lib32 libx32 mnt proc run srv tmp var
```

4. Cài python và các package cần thiết
```bash
apt update; apt-get -y install libgl1-mesa-glx libglib2.0-0 vim ffmpeg; apt -y install python3-pip
```
Nhập câu trả lời cần thiết nếu được hỏi
*(Ví dụ chọn Geographic area: 6 (Asia), Time zone: 30 (Ho_Chi_Minh))*
```text
root@zac2026:/# which python3
/usr/bin/python3
root@zac2026:/# python3 -V
Python 3.10.12
```

5. Cài đặt các thư viện cần thiết từ file requirements.txt hoặc tự install trong container
Trước hết chuyển tới thư mục code bằng lệnh
```bash
cd /code
pip install jupyterlab
pip install -r requirements.txt
```
Lưu ý môi trường bắt buộc phải cài đặt jupyterlab để chấm thời gian inference

6. Chỉnh sửa file /code/predict.sh
Ví dụ có 2 bước để chạy bộ test ra kết quả.
```bash
python3 /code/preprocessing.py
python3 /code/predict.py
```
File predict.py phải ghi kết quả ở /result/submission.jsonl (trong container, code phải tự tạo folder /result nếu folder chưa tồn tại)
```bash
bash /code/predict.sh
```
Output:
```text
preprocessing...
output will be saved in /result/submission.jsonl
```

7. Chỉnh sửa file /code/start_jupyter.sh
```bash
jupyter lab --port 9777 --ip 0.0.0.0 --NotebookApp.password='zac2026' --NotebookApp.token='zac2026' --allow-root --no-browser
```

8. Chỉnh sửa file predict_notebook.ipynb: Xem phụ lục ở cuối

9. Sau khi hoàn thành predict tiến hành lưu lại các thay đổi trên container. (thao tác ở terminal)
```bash
sudo docker commit [CONTAINER ID] [image name]:[tag name]
sudo docker commit zac2026 zac2026-teamname:v1
```

10. Kiểm tra docker lần cuối
10.1 Kiểm tra hàm predict để xuất submission.jsonl
Chạy predict.sh (các tham số về hyperparameters phải phải được set default trong file predict.py, BTC không chịu trách nhiệm nếu các bạn muốn thay đổi tham số này sau khi nộp bài)
sudo docker run –v [path to test data]:/data –v [current dir]:/result [docker name]
```bash
sudo docker run --gpus '"device=0"' -v /mnt/zac2026/data:/data:ro -v /mnt/zac2026/result:/result zac2026-btc-test-docker:v1 /bin/bash /code/predict.sh
```
Output stdout mẫu:
```text
preprocessing...
preprocessing: 634 mẫu, thiếu audio: 0
output will be saved in /result/submission.jsonl
load model: 2 ms
predict: 634 mẫu, 1128 ms, trung bình 1.8 ms/mẫu
```

Kết quả của file submission.jsonl sẽ được trả về ở thư mục /mnt/zac2026/result
```bash
$ pwd && ls result/
/mnt/zac2026
submission.jsonl
```

10.2 Kiểm tra jupyter có chạy được không.
Chạy start_jupyter.sh
```bash
sudo docker run -it --gpus '"device=0"' -p 9777:9777 -v /mnt/zac2026/_data:/data:ro -v /mnt/zac2026/result:/result zac2026-teamname:v1 /bin/bash /code/start_jupyter.sh
```
Truy cập local host ở port 9777
Nhập mật khẩu zac2026

Giao diện cuối cùng sau khi cài đặt môi trường thành công
Trong folder code phải có file predict_notebook.ipynb với nội dung như phần phụ lục
*(Danh sách các file trong /code: agent.py, predict.py, preprocessing.py, requirements.txt, start_jupyter.sh, predict_notebook.ipynb, predict.sh, README.md, saved_models, training_code)*

11. Xuất image ra và nộp bài.
```bash
sudo docker save zac2026-teamname:v1 | gzip > zac2026_TeamName.tar.gz
```
File zac2026_TeamName.tar.gz là file bạn cần nộp. Kiểm tra lại trên máy khác: docker load -i zac2026_TeamName.tar.gz rồi chạy lại bước 10.1.

---

## 6. Bổ sung bắt buộc về Training Code & Tài liệu mô tả
1. README.md mô tả ý tưởng
Các đội điền thêm README.md trình bày ngắn gọn ý tưởng của solution, gồm training và inference: model ASR, model LLM (tên, số tham số, context length), cách gọi tool / vòng lặp agent, dữ liệu và cách sinh dữ liệu tổng hợp (nếu có).

2. Cung cấp đầy đủ Training Code & Data
BTC sẽ sử dụng code và data trong thư mục training_code/ để reproduce lại quá trình training nhằm kiểm tra tính nhất quán của kết quả.
Vì BTC sẽ chạy reproduce có internet, các đội có thể:
* Upload training_data và models lên HuggingFace hoặc dịch vụ tương tự
* Trong training_code, cần ghi rõ URL tải xuống.
Lưu ý: dữ liệu và mô hình trên các nền tảng không được thay đổi sau deadline nộp docker. Base model dùng trong quá trình training không được đưa vào bên trong Docker để tránh làm Docker quá nặng. (chỉ đưa model đã fine-tune / weights dùng lúc inference).

3. Cố định seed
Để bảo đảm reproducibility, các đội phải:
* Set seed cố định trong training và inference.
* Đảm bảo mô hình reproduce lại từ code/data cho ra kết quả giống mô hình dùng trong inference.

---

## 7. Phụ lục: Cấu trúc viết Jupyter notebook để đo lường thời gian
Bên cạnh các tài liệu hướng dẫn thực thi các mã nguồn huấn luyện và dự đoán. Mỗi team cần chuẩn bị một Jupyter notebook để thuận tiện cho việc đánh giá thời gian. BTC sẽ dùng notebook này để đo lường thời gian chạy của mỗi test case.
Nội dung của file notebook này sẽ tương tự như file predict.py, BTC sẽ tính điểm thời gian từ bước load file cho tới bước inference ra kết quả cho mỗi testcase.
Notebook này sẽ thể hiện các bước của việc dự đoán được thực hiện tách rời nhau như: (1) Set Seed; (2) Nạp mô hình và tài nguyên; (3) đọc dữ liệu test cases (từng test case 1) (4) thực hiện dự đoán. Do vậy notebook này phải gồm ít nhất 3 ô (cell) tương ứng với 3 bước chính:

Bước 1: set seed cố định (đội thi tự chọn seed, điền seed vào trong notebook) và BTC chỉ thực hiện run lấy kết quả
```python
import os
import torch
import random
import numpy as np

def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(42) # Ví dụ cho seed bằng 42
```

Bước 2: Nạp mô hình và các tài nguyên cần thiết
```python
# không dùng API ngoài, vì inference sẽ không có internet
asr_model = ...
model = ...
```

Bước 3: Đọc nội dung các test case từ thư mục đầu vào
```python
import json, sys
from pathlib import Path

ROOT = Path("/data")
SPLIT = next(p.name for p in ROOT.iterdir() if (p / f"{p.name}_tools_catalog.json").exists())
sys.path.insert(0, str(ROOT / SPLIT))   # zaic_tools của split
from zaic_tools import ToolEnv

with open(ROOT / SPLIT / f"{SPLIT}.jsonl", encoding="utf-8") as f:
    test_cases = [json.loads(line) for line in f]
```

Bước 4: Thực hiện dự đoán và in ra kết quả cũng như thời gian.
```python
import time

all_result = []
for item in test_cases:                                                                                        # lần lượt từng mẫu
    t1 = time.perf_counter()
    env = ToolEnv(SPLIT, item["id"], root=ROOT)                                                                # đúng một ToolEnv cho mỗi mẫu
    run_agent(item, env)                                                                                       # ASR -> LLM -> env.call(...) -> ...
    tool_calls, state_hash = env.get_tool_calls(), env.get_state_hash()
    ms = int((time.perf_counter() - t1) * 1000)
    all_result.append({"id": item["id"], "tool_calls": tool_calls, "state_hash": state_hash, "time": ms})

Path("/result").mkdir(parents=True, exist_ok=True)
with open("/result/jupyter_submission.jsonl", "w", encoding="utf-8") as f:
    for r in all_result:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
```

(Mã nguồn mang tính chất tham khảo)

Lưu ý: BTC chỉ mở file notebook và run all cells, nhiệm vụ của các bạn phải đảm bảo các cells khi chạy không bị lỗi ở bước nào, và cuối cùng phải xuất ra được files:
/result/jupyter_submission.jsonl, cùng định dạng file submission.jsonl (có trường time ).

Để tránh bị overwrite kết quả khi chạy bước predict.py, đối với các kết quả được xuất ra khi chạy jupyter, các bạn phải thêm prefix là “jupyter_”

Các đội phải đảm bảo khi BTC chấm điểm thì điểm của file jupyter_submission.jsonl phải giống với submission.jsonl thì BTC mới dùng trường time của file này để đánh giá thời gian.

---

## 8. Upload docker
1. Lấy checksum MD5 của file docker zac2026_TeamName.tar.gz đã nén ở mục 5. Cấu trúc thư mục code
```bash
md5sum zac2026_TeamName.tar.gz
```
Tham khảo thêm cách check MD5 ở Windows và MacOS:
https://portal.nutanix.com/page/documents/kbs/details?targetId=kA07V000000LWYqS
Linux: https://www.geeksforgeeks.org/md5sum-linux-command/

2. Upload docker lên google drive
BTC sẽ download docker của các bạn về máy chủ để tiến hành bước kiểm tra kết quả cuối cùng.
Upload file docker đã nén lên dịch vụ storage của Google drive chỉnh sang chế độ share “Anyone with the link”

3. Nộp link google drive và checksum theo thông báo nộp bài của BTC
- Nộp qua form **“Solution Submission”** trên Zalo AI Challenge portal.
- Hạn chót nộp bài: **23:59 (GMT+7) ngày 16/11**.
- Mỗi đội được nộp tối đa **2 lần**; BTC sẽ chỉ đánh giá lần nộp cuối cùng.

Chúc các bạn thành công!
