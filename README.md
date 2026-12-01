# FL-IDS — NF-ToN-IoT-v2, 15 client

Kịch bản đầu tuning DNN/CNN bằng FedAvg theo số mẫu, sau đó train/test Centralized và FedAvg trên dữ liệu sạch với một seed 42. Mỗi mô hình có hai lượt train/test cuối, tổng cộng bốn lượt cho DNN và CNN.

Mở start_notebooks.cmd, chạy notebook 00 → 01 → 02 → 03 → 04 bằng kernel WSL. Notebook 04 có bảng và biểu đồ so sánh Centralized với FedAvg theo từng mô hình, từng test-client và pooled.

~~~bat
run.cmd plan
run.cmd prepare
run.cmd audit
run.cmd tune
run.cmd train
run.cmd results
~~~

Tuning 10 trial/DNN và 10 trial/CNN. Mỗi trial là một FedAvg sạch, 15 round × 3 local epoch. Chọn F1 Attack validation trung bình đều 15 client ở vòng cuối, hòa thì xét client thấp nhất, recall trung bình, FAR trung bình thấp hơn. Hai phương pháp Centralized và FedAvg dùng chung hyperparameter được chọn từ bước này.

FedAvg chạy 15 round × 3 local epoch và dùng vòng cuối. Centralized tối đa 45 epoch, early stopping val_loss patience 5, khôi phục epoch tốt nhất. Cùng seed 42 và cùng khởi tạo theo từng kiến trúc. Test được đánh giá sau khi đã chọn tham số bằng validation.

~~~bat
run.cmd tune --model cnn --max-new 1
run.cmd train --model dnn
run.cmd train --model cnn
~~~

configs/tuning.json là cấu hình kịch bản đầu. Kết quả sạch ở runs/ton_iot_15clients_baseline_a05_v1/results/. Bảng centralized_vs_fedavg.csv chứa các cặp so sánh và chênh lệch FL − Centralized. Có thêm all_evaluations.csv, per_class_metrics.csv, attack_detection_rates.csv, pooled_attack_detection_rates.csv, training_times.csv, confusion_matrices.json, learning.csv và biểu đồ PNG/PDF.

Notebook 05_robust_aggregation.ipynb dùng configs/robustness.json và robustness_workflow.py.
Năm phương pháp gồm **FedAvg theo số mẫu, Median, Trimmed Mean, FedAvg + L2 Clipping và Krum**.
Chỉ CNN, seed 42, ba tấn công chạy riêng: Attack → Benign, sign flipping λ = 1 và model replacement.
Quét m = 1–6 trong 15 client, tổng **90 lượt**; không có lượt sạch hoặc tuning mới trong kịch bản 2.

Tập fit cố định của kịch bản 2 có 1.553.014 mẫu. Quy tắc loại 8.000 mẫu fit cân bằng hai lớp với seed 2026
được giữ nguyên để tái lập các model đã lưu. Các mẫu bị loại không được dùng để huấn luyện mô hình tại server.
Validation/test và scaler fit-only của baseline giữ nguyên. Không dùng baseline sạch có 1.561.014 mẫu fit
để suy ra tổn thất tuyệt đối của các bộ tổng hợp trên tập con này.

Model replacement train Attack → Benign rồi gửi γΔ, γ bằng nghịch đảo tỷ trọng fit của nhóm độc hại.
Sign flipping train nhãn thật và gửi −Δ. Server biết số lượng m, không biết danh tính: Krum dùng bound = m,
Trimmed Mean cắt m giá trị mỗi phía từng tọa độ. Clipping dùng C = 1,793016817072163,
phân vị 90% của 225 norm client trong trial CNN FedAvg sạch được chọn.

~~~bat
run.cmd plan --config configs/robustness.json
run.cmd robust --scenarios fedavg_weighted
run.cmd robust --scenarios median
run.cmd robust --scenarios trimmed_mean
run.cmd robust --scenarios clipped_fedavg
run.cmd robust --scenarios krum
run.cmd results --config configs/robustness.json
~~~

Kết quả tại runs/ton_iot_15clients_security_sweep_v2/results/: pooled_evaluations.csv có 90 dòng,
all_evaluations.csv có 1.440 dòng, paired_vs_fedavg.csv có 1.152 dòng.
History lưu 15 round cho mỗi lượt; test lấy model vòng cuối. Một seed không cho phép ước lượng CI giữa seed.
Notebook có thể chạy từng phương pháp; lượt hoàn tất được tái sử dụng khi identity phù hợp.
Các identity được cập nhật theo phạm vi năm phương pháp, đồng thời giữ original_fit_identity trong
scope_migration để truy xuất các lượt đã train; không giả định đã huấn luyện lại khi chỉ đổi metadata.

Dữ liệu/tuning baseline và bốn lượt sạch vẫn dùng runs/ton_iot_15clients_security_a05_v1/
và runs/ton_iot_15clients_baseline_a05_v1/results/. Không cần chạy lại notebook 00–04.
Mở notebook 05 và chạy từ cell đầu để nạp cấu hình; lưu notebook để giữ output.
Trong WSL: source ./environment.sh rồi python -u -B notebooks/execute_security_notebook.py.

Client được mô phỏng tuần tự bằng TensorFlow trên GPU WSL; Adam reset mỗi vòng.
Xem PROTOCOL.md cho giả định, công thức và giới hạn. Kiểm thử: python -B -m unittest discover -s tests -v.
Smoke test: tests/smoke_security_sweep.py dùng dữ liệu tổng hợp, không ghi model thực nghiệm thật.

## Nội dung nộp lên GitHub

Kho mã gồm các module Python, cấu hình trong `configs/`, sáu notebook trong `notebooks/`,
các script khởi chạy, kiểm thử và tài liệu quy trình. Báo cáo Word được giữ trên máy,
không đưa lên GitHub.

`dataset/`, `data_splits/` và `runs/` được giữ trên máy và loại khỏi Git bằng `.gitignore`.
Các thư mục này chứa CSV nguồn, phân hoạch, dữ liệu đã xử lý, model và kết quả thực nghiệm;
chúng không phải file tạm. Cache, checkpoint tự lưu của Jupyter, `tmp/` và `.tmp/` cũng được bỏ qua.

Để chạy trên máy mới, chuẩn bị môi trường WSL/Python theo `requirements.txt` và `environment.sh`,
đặt CSV nguồn tại `dataset/NF-ToN-IoT-v2/NF-ToN-IoT-v2.csv` rồi thực hiện notebook 00–05
theo hướng dẫn trên. SHA-256 của CSV được khai báo trong `configs/base.json`.
Các bước tiền xử lý và huấn luyện sẽ tạo lại thư mục dữ liệu và kết quả cục bộ.
