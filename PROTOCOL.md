# Protocol — Centralized và FedAvg trên 15 client

Kịch bản đầu dùng dữ liệu sạch, seed 42, hai kiến trúc DNN/CNN. Tuning mỗi kiến trúc bằng 10 trial FedAvg theo số mẫu trên validation. Sau lựa chọn, train/test một Centralized và một FedAvg cho từng kiến trúc. Tổng cộng bốn final fit.

CSV nguồn và SHA-256 khai báo trong configs/base.json. 39 predictor loại IP/port. Nhóm theo hash float64 raw input, loại toàn nhóm nếu xung đột Benign/Attack, giữ dòng nguồn đầu tiên của nhóm còn lại. Metadata giữ loại Attack đại diện, mask các nhãn nguồn và cờ đa nghĩa.

Giữ tất cả input Attack sạch, lấy Benign không hoàn lại trong trần 2.500.000. Hash input SplitMix64 seed 42 tách fit/validation/test mục tiêu 63/7/30. Một vector Dirichlet 15 chiều với α = 0,5 được rút riêng cho Benign và chín loại Attack, cùng vector áp dụng trên ba split. Largest remainder làm tròn số mẫu. Mỗi input và source row thuộc đúng một trong 45 phân hoạch. Scaler fit-only Log + Z-score riêng client, clip [-8,8].

DNN/CNN, BCE, sigmoid, threshold 0,5. Các cặp Centralized và FedAvg bắt đầu cùng khởi tạo theo kiến trúc và seed 42, dùng chung hyperparameter chọn từ tuning FedAvg. Client Adam reset khi nhận model chung ở mỗi vòng. Server nhận Δ_i = w_i − w_t và cập nhật w_(t+1) = w_t + Σ_i(m_i/Σ_j m_j)Δ_i. Trọng số dùng số mẫu fit thực tế trong manifest. Cả 15 client tham gia, mô phỏng tuần tự trên GPU.

Tuning chạy 15 round × 3 local epoch cho mỗi trial. Chọn mean client F1 Attack tại vòng 15. Hòa điểm ưu tiên min client F1, mean recall, mean FAR thấp hơn, rồi trial xuất hiện trước. Test dành cho đánh giá cuối. Các trial và final fit đã hoàn tất vẫn hợp lệ khi thay đổi riêng nơi xuất kết quả hoặc kế hoạch lặp, với cơ chế kiểm tra identity và xác minh các hàm huấn luyện giữ nguyên.

FedAvg final dùng round 15. Centralized học trên fit của cả 15 client, tối đa 45 epoch, early stopping min val_loss patience 5 và khôi phục epoch tốt nhất. Mỗi final fit test một lần. Lưu weights, history validation, dự đoán, row ID và confusion matrix trên từng test-client.

Kết quả kịch bản đầu ở runs/ton_iot_15clients_baseline_a05_v1/results/. Bảng centralized_vs_fedavg.csv so sánh từng mô hình trên cùng test-client và pooled, ghi chênh lệch FL − Centralized. Chỉ số gồm Accuracy, Precision/Recall/F1 Attack, Macro-F1, FAR, FNR, MCC, balanced accuracy, ROC-AUC và AP. Cột pr_auc là Average Precision. Báo cáo recall theo loại Attack bằng metadata của bài toán binary.

## Kịch bản 2 — security_sweep_v2

CNN, 15 client, seed 42, 15 round × 3 local epoch, Adam và tham số CNN đã tune ở kịch bản 1.
Năm bộ tổng hợp: FedAvg, Median, Trimmed Mean, FedAvg + L2 Clipping, Krum.

Tập fit cố định gồm 1.553.014 mẫu. Loại không hoàn lại 4.000 Benign và 4.000 Attack từ fit,
seed 2026; giữ nguyên các hàng đã dùng để huấn luyện những model được lưu.
excluded_indices.npy và manifest ghi chính xác hàng bị loại theo từng client.
Các hàng bị loại không tham gia huấn luyện mô hình server; scaler baseline, validation/test giữ nguyên.
Số mẫu và tỷ trọng FedAvg tính theo phần fit còn lại. Baseline sạch dùng nhiều hơn 8.000 mẫu fit,
do đó chỉ dùng làm khung tham chiếu; đối chứng chính là FedAvg cùng tấn công, m và seed.

- FedAvg lấy trung bình delta theo số mẫu fit.
- Median lấy trung vị từng tọa độ, vị trí 8 trong 15 giá trị.
- Trimmed Mean cắt m giá trị mỗi phía, trung bình 15 − 2m giá trị còn lại.
- Clipping giới hạn norm L2 toàn delta ở C rồi lấy trung bình theo số mẫu. C là phân vị 90%
  của 225 norm trong trial CNN FedAvg sạch được chọn, đóng băng trước các lượt đầu độc.
- Krum cộng bình phương khoảng cách tới 15 − m − 2 hàng xóm gần nhất và chọn đúng một delta.

Server biết đúng số lượng m client độc hại, không nhận danh tính để lọc. Bound của Krum và trim bằng m.
Quét m = 1–6; tất cả mức thỏa n ≥ 2m + 3 và n > 2m. Điều kiện số lượng không bảo đảm hiệu quả
trong môi trường non-IID. Cohort lồng nhau theo seed, dùng chung giữa phương pháp/tấn công.

Ba tấn công độc lập, bắt đầu từ round 1:

1. Label flipping đổi mọi Attack thành Benign chỉ trong fit của cohort độc hại.
2. Sign flipping giữ nhãn thật và gửi −Δ; λ = 1 không làm thay đổi norm.
3. Model replacement train Attack → Benign rồi gửi γ(w_target − w_t), với γ = 1 / Σ p_i của
   cohort độc hại. Đây là bù trọng số theo số mẫu, chưa bảo đảm thay thế chính xác nếu các client
   trung thực còn cập nhật; không dùng trigger backdoor.

5 phương pháp × 3 tấn công × 6 mức × 1 CNN × 1 seed = **90 lượt cuối**; không có m = 0.
Pooled_evaluations có 90 dòng; all_evaluations có 90 × 16 = 1.440 dòng;
paired_vs_fedavg có 4 × 3 × 6 × 16 = 1.152 dòng. Mỗi model dùng checkpoint round 15;
không dùng test để chọn tham số/vòng. Trung bình qua m chỉ là thống kê mô tả, không phải lặp độc lập.

Thời gian train chỉ gồm huấn luyện client và tổng hợp, chưa gồm validation/test/truyền mạng.
Phân hoạch seed 42, α = 0,5 và baseline giữ nguyên. Identity hiện hành bảo vệ code/config/subset;
scope_migration lưu identity gốc của model đã train khi thu hẹp danh sách phương pháp.
Weights, dự đoán và tensor huấn luyện của năm phương pháp giữ nguyên qua đợt cập nhật phạm vi.

Nguồn công thức: McMahan et al. (2017), https://proceedings.mlr.press/v54/mcmahan17a.html;
Yin et al. (2018), https://proceedings.mlr.press/v80/yin18a.html;
Blanchard et al. (2017), https://proceedings.neurips.cc/paper_files/paper/2017/hash/f4b9ec30ad9f68f89b29639786cb62ef-Abstract.html;
Bagdasaryan et al. (2020), https://proceedings.mlr.press/v108/bagdasaryan20a.html.
