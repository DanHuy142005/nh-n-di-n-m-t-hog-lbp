# Nhận diện khuôn mặt bằng LBP và HOG

Chương trình nhận diện khuôn mặt qua webcam hoặc video, có hỗ trợ kính, khẩu trang và mặt nghiêng. Chạy cục bộ trên CPU bằng OpenCV/Dlib; không dùng CNN/YOLO.

## Chạy chương trình

Nhấp đúp `run.bat` để mở **Face Studio**. Chọn nguồn và phương pháp, rồi nhấn **Bắt đầu** để xem webcam hoặc video ngay trong vùng **Video**. Ví dụ, nguồn `0` mở webcam mặc định. Dùng **Dừng webcam**, **Dừng video** hoặc **Esc** để dừng. Ảnh tĩnh mở trong cửa sổ riêng.

- Nguồn `0`, `1`... là chỉ số webcam.
- **Chọn file** để mở video hoặc ảnh.
- Khẩu trang, kính và hỗ trợ tìm mắt luôn được bật.
- Nhấn **q/Esc** để dừng webcam/video và trở về cửa sổ chọn.
- Với file video, chọn **Phân tích video…** hoặc **So sánh HOG/LBP…** và chọn nơi lưu kết quả.

LBP luôn vẽ **hình vuông đứng thẳng**, kể cả khi đầu nghiêng; HOG vẽ hình chữ nhật đứng thẳng. Kích thước hiển thị lấy theo kích thước riêng của đầu thay vì hình chữ nhật bao ngoài ảnh xoay, giúp tránh phình khung do góc nghiêng. Tracking vẫn giữ góc đầu bên trong để theo dõi và phân tích kính/khẩu trang.

Video và webcam nằm giữa cửa sổ, bên trái là **Thống kê theo phương pháp** và bên phải là **Nhận diện**. Ba ô dưới vùng xem hiển thị **Hiện tại**, **Cao nhất** và **Tổng track**. Nhãn nhỏ dưới khung cam và trong bảng nhận diện dùng `normal` cho mặt bình thường, `mask` cho mặt đeo khẩu trang và `glasses` cho mặt đeo kính. Nếu cùng phát hiện khẩu trang và kính, chương trình ưu tiên `mask`.

Bảng góc trái của hình xem trước hiển thị phương pháp, FPS, thời gian phân tích, số mặt, độ phân giải và thời điểm video hoặc thời gian mở webcam. Nếu lượt quét LBP trên webcam bỏ sót mặt trong vùng tối, chương trình thử tăng tương phản cục bộ trên ảnh thu nhỏ và xác nhận vùng mặt bằng hai cascade.

Video bắt đầu phát ngay khi hiển thị ảnh đầu. Với HOG, Dlib nạp mô hình trước khi mở hình. Luồng nền phân tích ảnh đầu trong khi video chạy, nên khung mặt có thể xuất hiện sau vài frame. Optical flow theo dõi chuyển động và lượt quét Haar Alt2 hỗ trợ tìm lại mặt khi người trong hình cúi, ngửa hoặc quay đầu.

## Phân tích file video

- **Phân tích video…** chạy phương pháp đang chọn. Giao diện quét nhận diện cách nhau khoảng 0,36 giây theo thời gian video, dùng ảnh dò rộng tối đa 640 px và theo dõi khuôn mặt trên từng frame. Chương trình đọc trước một khung hình trong khi xử lý khung hình hiện tại.
- **So sánh HOG/LBP…** đọc video một lần và chạy đồng thời hai phương pháp. Hai nửa vùng video hiển thị cùng một khung hình nguồn và tự phát đồng bộ sau khi phân tích xong.
- **Thống kê theo phương pháp** hiển thị số frame, số mặt hiện tại, mức cao nhất, tổng track và tốc độ xử lý. Bấm vào một hàng trong **Nhận diện** để xem nguồn của điểm gốc.
- Chọn **Trích xuất ảnh mặt** để lưu ảnh gốc đầu tiên của mỗi track. **Làm mờ mặt trong MP4** làm mờ các vùng đã phát hiện trong video kết quả. Nếu chọn cả hai, thư mục ảnh mặt vẫn chứa ảnh gốc. Các mặt bị bỏ sót có thể còn thấy trong MP4.
- Thư mục phiên chứa `history.sqlite3`, báo cáo CSV, video MP4 chú thích và ảnh mặt nếu đã chọn trích xuất. MP4 giữ FPS nguồn và chỉ chứa hình.

Mỗi phương pháp giữ ID riêng. [PySceneDetect](https://www.scenedetect.com/docs/0.6.7/api/detectors.html#scenedetect.detectors.content_detector.ContentDetector) phát hiện cắt cảnh, kết thúc track cũ và buộc phát hiện lại ở frame đầu cảnh mới. ID có thể đổi sau khi một người rời cảnh hoặc mất dấu lâu. Phân tích ghi đủ frame đọc được nên thời gian chạy phụ thuộc cấu hình máy và độ phân giải.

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

# So sánh độc lập, trích ảnh mặt và xuất MP4 làm mờ
./run.bat --source video.mp4 --report-dir reports/demo --compare --face-crops --blur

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
| `--report-dir` | Không phân tích | Thư mục trống nhận SQLite, CSV và MP4 |
| `--compare` | Tắt | So sánh HOG/LBP độc lập, đi cùng `--report-dir` |
| `--face-crops` / `--blur` | Tắt | Lưu ảnh theo ID / làm mờ vùng mặt trong MP4 phân tích |

CSV của Face Studio ghi thống kê, cảnh, từng quan sát và timeline theo file video. Các tham số Dataset cũ `--dataset`, `--report`, `--save-images` và `--faces-only` đã nghỉ dùng.

## Mã nguồn và model

- `main.py`: giao diện, webcam, video và đầu vào ảnh.
- `studio.py`: cửa sổ xem webcam, phân tích và phát đồng bộ kết quả HOG/LBP.
- `video_analysis.py`: chia cảnh, gán ID, SQLite và xuất kết quả.
- `detectors.py`: LBP chính diện/nghiêng/xoay và adapter HOG.
- `HOG/detector.py`: gọi bộ phát hiện mặt HOG của Dlib.
- `maskdetection.py`: hỗ trợ mặt bị che, kính, mắt và ước lượng khẩu trang.
- `realtime.py`: luồng nền, optical flow, phát hiện lại và lọc track bị trôi.
- `utils.py`: tiền xử lý, khung hiển thị và nhịp phát video.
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
