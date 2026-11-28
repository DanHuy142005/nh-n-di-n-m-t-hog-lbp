# Nhận diện khuôn mặt bằng LBP và HOG

Chương trình nhận diện khuôn mặt qua webcam hoặc video, có hỗ trợ kính, khẩu trang và mặt nghiêng. Chạy cục bộ trên CPU bằng OpenCV/Dlib; không dùng CNN/YOLO.

## Chạy chương trình

Nhấp đúp `run.bat`, chọn **LBP** hoặc **HOG (Dlib)**, chọn nguồn rồi nhấn **Bắt đầu**.

- Nguồn `0`, `1`... là chỉ số webcam.
- **Chọn file** để mở video hoặc ảnh.
- Khẩu trang, kính và hỗ trợ tìm mắt luôn được bật.
- Nhấn **q/Esc** để dừng webcam/video và trở về cửa sổ chọn.
- Giao diện không có nút xuất CSV hoặc tùy chọn tắt hỗ trợ kính/mắt.

LBP luôn vẽ **hình vuông đứng thẳng**, kể cả khi đầu nghiêng; HOG vẽ hình chữ nhật đứng thẳng. Kích thước hiển thị lấy theo kích thước riêng của đầu thay vì hình chữ nhật bao ngoài ảnh xoay, giúp tránh phình khung do góc nghiêng. Tracking vẫn giữ góc đầu bên trong để theo dõi và phân tích kính/khẩu trang.

Khung cam đánh dấu khuôn mặt. Cửa sổ xem tự co giãn và giữ tỷ lệ ảnh khi bạn thay đổi kích thước. Webcam/video có thông số phương pháp, FPS, thời gian phân tích và số mặt ở góc trên trái. FPS hiển thị khác với số lượt chạy mô hình mỗi giây vì detector chạy nền/định kỳ và tracking cập nhật giữa các lượt.

Video hiển thị ảnh đầu ngay, giữ ảnh này trong lúc phân tích lần đầu rồi bắt đầu phát, giúp giữ được khuôn mặt xuất hiện đầu clip. Trong lúc phát, optical flow theo dõi chuyển động; MIL và lượt quét Haar Alt2 trong vùng đầu đã xác nhận hỗ trợ khi cúi/ngửa hoặc quay mặt làm HOG/LBP tạm bỏ sót. Mỗi mặt có mã theo dõi tạm thời để tránh giữ cả khung cũ lẫn khung mới. Việc tìm lại được kiểm tra bằng vị trí, kích thước, màu tương đối và mắt trong vùng mặt; không cần huấn luyện lại.

## Mang sang máy Windows khác

Chép thư mục dự án và mở `run.bat` trên Windows 10/11 64-bit. Lần thiết lập đầu cần Internet và quyền ghi vào thư mục dự án. `bootstrap.ps1` tự tìm Python 3.12 x64, tải Python 3.12.10 từ python.org nếu thiếu, kiểm tra chữ ký, tạo `.venv` và cài thư viện trong `requirements.txt`. Không cần nhấn Enter giữa các bước. Môi trường cũ không chạy được được đổi tên để giữ lại.

Giữ `run.bat`, `bootstrap.ps1`, `requirements.txt`, các module Python chính và các model ở đúng vị trí. Không cần chép `.venv`, `.venv.backup.*`, `.logs`, `tests` hoặc `ko sử dung` để chạy chương trình. Có thể chép `video test` nếu muốn dùng các video mẫu.

Nhật ký thiết lập: `.logs/setup.log`. Nếu khởi động lỗi, chạy `./run.bat` từ PowerShell để đọc thông báo.

## Chạy bằng lệnh

```powershell
# Webcam LBP / HOG, luôn có hỗ trợ kính, mắt và khẩu trang
./run.bat --method lbp --source 0
./run.bat --method hog --source 0

# Video
./run.bat --method lbp --source "video test/7550663-hd_1920_1080_30fps.mp4"

# Ghi video kết quả vào tên file mới
./run.bat --method hog --source video.mp4 --output detected.mp4

# Kiểm tra không mở cửa sổ
./run.bat --source video.mp4 --headless --max-frames 60

# Danh sách tham số
./run.bat --help
```

| Tham số | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `--source` | `0` | Webcam hoặc đường dẫn video/ảnh |
| `--method` | `lbp` | `lbp` hoặc `hog` |
| `--resize-width` | `640` | Chiều rộng hiển thị/xử lý, giữ tỉ lệ ảnh; 0 giữ nguyên |
| `--scale-factor` | `1.1` | Bước quét LBP/Haar, lớn hơn 1 |
| `--min-neighbors` | `4` | Số lân cận cascade tối thiểu |
| `--min-size W H` | `24 24` | Kích thước mặt tối thiểu |
| `--upsample` | `0` | Tăng tháp ảnh HOG, tốn CPU hơn |
| `--hog-threshold` | `0.15` | Ngưỡng điểm HOG; tăng để lọc kết quả yếu |
| `--frontal-only` | Tắt | Tắt các lượt quét mặt nghiêng LBP bổ sung |
| `--video-detect-width` | `960` | Chiều rộng tìm mặt video, độc lập với hiển thị |
| `--redetect-interval` | `0.6` | Khoảng thời gian phát hiện lại video, tính bằng giây |
| `--output` | Không lưu | Video `.avi`/`.mp4` hoặc ảnh kết quả, dùng tên file mới |
| `--headless` | Tắt | Chạy không mở cửa sổ OpenCV |
| `--max-frames N` | Không giới hạn | Dừng sau N khung video |

Chức năng Dataset/CSV đã được gỡ khỏi chương trình. Các tham số `--dataset`, `--report`, `--save-images` và `--faces-only` không còn được hỗ trợ.

## Mã nguồn và model

- `main.py`: giao diện, webcam, video và đầu vào ảnh.
- `detectors.py`: LBP chính diện/nghiêng/xoay và adapter HOG.
- `HOG/detector.py`: gọi bộ phát hiện mặt HOG của Dlib.
- `maskdetection.py`: hỗ trợ mặt bị che, kính, mắt và ước lượng khẩu trang.
- `realtime.py`: luồng nền, optical flow, phát hiện lại và lọc track bị trôi.
- `utils.py`: tiền xử lý, khung hiển thị và thông số FPS.
- `helper.py`: đọc ảnh/XML/video an toàn với đường dẫn có dấu.
- `models/lbpcascade_frontalface.xml`: LBP chính diện.
- `LBP mat ngang/lbpcascade_profileface.xml`: LBP mặt nghiêng.
- `haarcascade_eye_tree_eyeglasses.xml`: bộ tìm mắt hỗ trợ kính. Các Haar bổ sung đi kèm OpenCV.

`ko sử dung/evaluation.py` và `ko sử dung/README-lich-su.md` chỉ lưu mã/tài liệu lịch sử, không được chương trình gọi.

## Kiểm thử và giới hạn

```powershell
./.venv/Scripts/python.exe -m unittest discover -s tests -q
```

Bộ kiểm thử gồm video thực tế `video test/7506877-uhd_3840_2160_25fps.mp4`, đường dẫn có dấu, giao diện, tracking nhiều người, chuyển khẩu trang mô phỏng, lọc mắt sai, loại khung trôi xuống áo và hình vuông LBP ở các góc ±15°, ±30°, ±45°. Các kiểm tra dùng ảnh Dataset/SVM/launcher mẫu cũ tự bỏ qua nếu thiếu tệp; không cần chúng để chạy webcam/video. Nhật ký gần nhất ở `.logs/video-pose/tests.txt`.

Lần kiểm tra ngày 28/11/2026: 144 bài, 129 đạt và 15 bỏ qua do thiếu dữ liệu mẫu cũ. Phát lại clip 4K/25 FPS trên ở kích thước hiển thị 640×360, phân tích tối đa 960×540, đạt khoảng 25 FPS cho cả hai phương pháp; đây là FPS phát/tracking, không phải tốc độ chạy detector. Kết quả và ảnh kiểm tra ở `.logs/video-pose/preview-summary.json` và `result-*.png`. Vẫn có đoạn mất mặt tạm thời, nhiều hơn ở LBP; số khung vẽ được không được coi là độ chính xác vì video chưa có nhãn đối chiếu.

Khẩu trang và kính được ước lượng bằng đặc trưng ảnh, không phải mô hình phân loại đã được huấn luyện riêng. HOG/LBP vẫn có thể bỏ sót khi ngửa đầu, che khuất hoặc nghiêng quá mạnh; hiệu năng phụ thuộc máy và ánh sáng. Các ảnh chụp màn hình trong `lỗi` có sẵn chữ/khung nên chỉ phục vụ kiểm thử hồi quy, không phải bộ nhãn để tính độ chính xác trên video thực tế.
