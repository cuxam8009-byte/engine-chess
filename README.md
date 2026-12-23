# SIBIDI Chess Engine

Repository công khai chứa mã nguồn engine SIBIDI và cấu hình đóng gói cho Linux/Docker.

## Files
- `engine_v8.cpp`: bản mã nguồn được tải lên nguyên trạng từ tệp người dùng cung cấp. Phần comment đầu tệp tự ghi phiên bản nội bộ là **SIBIDI v6**; tên file là engine_v8.cpp.
- `engine.cpp`: bản đóng gói cho MachinePlay, giữ thuật toán từ source trên, đổi UCI identity thành SIBIDI và tắt OwnBook mặc định.
- `Dockerfile`: build engine Linux x86_64 và đóng gói mạng NNUE ở đường dẫn `/engine/sibidi.nnue`.

## Build
Cần đặt file mạng NNUE tên chính xác là `sibidi.nnue` ở thư mục gốc repository, sau đó chạy:

```sh
docker build -t sibidi .
```

## NNUE status
**Mạng NNUE chưa được commit vào repository.** Hai bản NNUE đính kèm trong phiên làm việc có cùng kích thước 3,163,184 bytes và cùng SHA-256:
`13b625ca07f7c95f048834add8661421259348c9ba301fca19356849219fa15a`.
Không thay đổi nội dung nhị phân. Cần tải file lên với tên `sibidi.nnue` trước khi build Docker.

## Notes
- Engine source được giữ lại riêng dưới tên `engine_v8.cpp`; file `engine.cpp` là bản đóng gói có thay đổi UCI identity và OwnBook mặc định.
- Chưa chạy Docker build hoặc upload lên MachinePlay trong bước này.
