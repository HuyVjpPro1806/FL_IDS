# FL-IDS

Project ứng dụng học liên kết (Federated Learning) vào phát hiện xâm nhập mạng trên bộ dữ liệu NF-ToN-IoT-v2. Sử dụng DNN và CNN trên 15 client non-IID để so sánh huấn luyện tập trung với FedAvg và đánh giá các phương pháp tổng hợp trước tấn công đầu độc.

## Cách chạy

1. Chuẩn bị WSL Ubuntu 22.04, Python 3.10 và môi trường `/opt/flids-tf` với các thư viện trong `requirements.txt`.
2. Đặt dữ liệu tại `dataset/NF-ToN-IoT-v2/NF-ToN-IoT-v2.csv`.
3. Trên Windows, chạy `start_notebooks.cmd` và mở địa chỉ JupyterLab hiển thị.
4. Chọn kernel WSL, chạy lần lượt các notebook từ `00_environment.ipynb` đến `05_robust_aggregation.ipynb`, rồi lưu notebook.

Các bảng kết quả và biểu đồ được lưu trong `runs/`.
