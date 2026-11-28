# Phát hiện khuôn mặt, khẩu trang và kính bằng Python

Ảnh Dataset, kết quả/ảnh kiểm thử cũ, notebook và code tham khảo đã chuyển vào **`ko sử dung`**. Chạy webcam/video vẫn dùng `run.bat` hoặc `main.py`; video mẫu giữ trong `video test`. Các model XML cần thiết vẫn ở vị trí cũ. `tests` được giữ để kiểm tra hồi quy; ảnh kiểm thử được đọc từ thư mục lưu trữ. Báo cáo mới có thể tạo lại thư mục `artifacts`.

Chạy `main.py` để chọn webcam, ảnh hoặc video. LBP là mặc định. Chế độ phân tích khẩu trang/kính đã bật sẵn, kết hợp LBP với Haar và cặp mắt để hỗ trợ khuôn mặt bị che. Chương trình xử lý cục bộ bằng OpenCV/NumPy trên CPU.

## Chạy ngay

Nhấp đúp `run.bat`, hoặc dùng Python trong môi trường đã cài:

```powershell
.\.venv\Scripts\python.exe main.py
```

### Mang sang máy Windows khác

Chép nguyên thư mục dự án rồi nhấp đúp `run.bat`. Máy cần Windows 10/11 64-bit, quyền ghi vào thư mục dự án và Internet khi thiết lập lần đầu. Không cần chép `.venv`, `.venv.backup.*`, `.logs`, `tests` hoặc `ko sử dung` để chạy webcam/video; giữ các file Python chính, `bootstrap.ps1`, `requirements.txt`, `HOG/detector.py` và các XML ở nguyên vị trí.

`run.bat` gọi `bootstrap.ps1` để tự tìm Python 3.12 64-bit. Nếu chưa có, script tải Python 3.12.10 từ [python.org](https://www.python.org/downloads/release/python-31210/), kiểm tra chữ ký rồi [cài im lặng cho người dùng hiện tại](https://docs.python.org/3.12/using/windows.html#installing-without-ui), không sửa PATH hệ thống. Sau đó tự tạo `.venv`, cài đúng phiên bản OpenCV/NumPy/Dlib bằng wheel và mở chương trình. Môi trường cũ không chạy được sẽ được đổi tên thành `.venv.backup.<thời gian>`, không xóa dữ liệu. Những lần sau dùng lại môi trường đã có, không cài lại nếu các thư viện hợp lệ.

Không có lệnh `pause` hoặc bước yêu cầu nhấn Enter. Script cũng tắt Quick Edit trong console để việc chọn chữ không làm treo tiến trình. Nhật ký thiết lập gần nhất ở `.logs/setup.log`. Nếu có lỗi, chạy `./run.bat` từ PowerShell để đọc thông báo; chương trình trả mã lỗi thay vì dừng chờ phím. Tham số vẫn được chuyển tiếp, ví dụ `./run.bat --method hog --source 0`.

Đây là trình tự thiết lập tự động cho Windows, không phải bản exe độc lập: máy mới chưa có Python/thư viện vẫn cần tải chúng ở lần chạy đầu.

Trong cửa sổ, giữ **LBP**, nguồn **0** và tùy chọn **Phân tích khẩu trang/kính + hỗ trợ Haar và cặp mắt**, rồi nhấn **Bắt đầu**. Có thể chọn ảnh/video bằng **Chọn file**. Nút **Kiểm tra Dataset → báo cáo CSV** chạy thư mục `ko sử dung/Dataset` và lưu CSV có thời gian vào `artifacts`.

- Khung xanh: ước lượng có khẩu trang (`Mask`).
- Khung cam: ước lượng không có khẩu trang (`No mask`).
- Khung vàng: chưa đủ thông tin về khẩu trang (`Unknown`).
- Khung nhỏ xanh dương: mắt được phát hiện.

Khung mặt/mắt không gắn chữ hoặc nhãn trạng thái. Webcam và video có bảng thông số gọn ở góc trên trái để so sánh LBP/HOG; ảnh tĩnh chỉ vẽ khung. Trạng thái chi tiết còn được ghi vào console khi xử lý ảnh và CSV khi chạy Dataset.

Nhấn **q/Esc** để thoát camera/video hoặc dừng dataset và trở lại cửa sổ chọn. Với ảnh tĩnh, nhấn phím bất kỳ. IDE cần chọn interpreter `.venv\Scripts\python.exe`.

## Chạy bằng dòng lệnh

```powershell
# Webcam, phân tích khẩu trang và kính đã bật mặc định
.\.venv\Scripts\python.exe main.py --source 0

# Ảnh; thêm --headless để chỉ in kết quả
.\.venv\Scripts\python.exe main.py --source "ko sử dung/Dataset/withmask/with_mask_76_count_1.jpg"

# Video; lưu khung và nhãn, không có âm thanh
.\.venv\Scripts\python.exe main.py --source video.mp4 --output detected.mp4

# Dataset và báo cáo; chọn tên CSV mới khi chạy lại
.\.venv\Scripts\python.exe main.py --dataset --headless --report output.csv

# Lưu cả ảnh đã vẽ khung, giữ cấu trúc thư mục con
.\.venv\Scripts\python.exe main.py --dataset "ko sử dung/Dataset" --headless --report results.csv --save-images detected_images

# Chỉ chạy bộ phát hiện mặt đã chọn, bỏ phân tích khẩu trang/kính
.\.venv\Scripts\python.exe main.py --source 0 --faces-only

# Giới hạn kiểm tra bằng số khung hình
.\.venv\Scripts\python.exe main.py --source 0 --headless --max-frames 5

.\.venv\Scripts\python.exe main.py --help
```

`run.bat` cũng chuyển tiếp các tham số dòng lệnh. Đường dẫn nguồn tương đối tính từ thư mục chạy; XML và Dataset mặc định tính từ thư mục chứa `main.py`. Đầu ra phải có tên mới và thư mục cha tồn tại; `--save-images` tạo thư mục đích nếu cần. Không đặt thư mục ảnh đầu ra bên trong Dataset khi đánh giá lại để tránh đếm cả ảnh đã sinh.

| Tham số | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `--source` | `0` | Webcam theo chỉ số ASCII, hoặc đường dẫn ảnh/video |
| `--method` | `lbp` | `lbp` hoặc `hog` (cần Dlib) |
| `--faces-only` | Tắt | Chỉ chạy bộ phát hiện mặt đã chọn; tắt phân tích và Haar/mắt bổ sung |
| `--frontal-only` | Tắt | Với LBP, bỏ các lượt quét nghiêng và mặt ngang bổ sung |
| `--resize-width` | `640` | Chiều rộng xử lý; 0 giữ nguyên; giữ tỷ lệ ảnh |
| `--scale-factor` | `1.1` | >1, hữu hạn; quét LBP/Haar |
| `--min-neighbors` | `4` | >=0; LBP, Haar tối thiểu 4 |
| `--min-size W H` | `24 24` | Kích thước mặt tối thiểu |
| `--upsample` | `0` | >=0; chỉ HOG; 0 như mẫu webcam, 1 hỗ trợ mặt nhỏ nhưng tốn CPU hơn |
| `--hog-threshold` | `0.15` | Ngưỡng điểm HOG gốc; tăng để bỏ kết quả yếu, không phải xác suất |
| `--output` | Không lưu | Ảnh đầu ra, hoặc video `.avi`/`.mp4` |
| `--headless` | Tắt | Không mở cửa sổ OpenCV |
| `--max-frames N` | Không giới hạn | Dừng sau N khung hình/ảnh dataset |
| `--dataset [DIR]` | Không chạy dataset | Không truyền DIR: dùng `ko sử dung/Dataset` |
| `--report` | Không lưu CSV | Báo cáo cho `--dataset` |
| `--save-images DIR` | Không lưu ảnh | Ảnh có khung cho `--dataset` |

Webcam tự động chạy nhận diện trong luồng riêng, giữ tối đa một khung chờ mới nhất để tránh tích lũy độ trễ. Sau lần tìm thấy đầu tiên, khung được duy trì bằng optical flow và đối chiếu hình ảnh vùng mắt/trán ở từng khung mới. Một lần bỏ sót mắt không xóa khung; mặt vẫn khớp hình ảnh sẽ tiếp tục được theo dõi dù bộ nhận diện chưa tìm lại được trong nhiều lần quét. Các kết quả nhận diện đến chậm được đưa về vị trí hiện tại và làm mượt, thay vì xóa rồi tạo lại toàn bộ khung. Khi người rời camera hoặc không còn khớp hình ảnh, khung được bỏ. Tìm mắt ở độ phân giải hiển thị giúp tìm mặt bị khẩu trang che, cả khi bắt đầu đã đeo khẩu trang. Mẫu màu da được chọn từ phần mặt còn lộ để giảm ảnh hưởng tóc và ánh sáng webcam.

FPS được in ra console khi thoát. Với webcam, FPS này là tốc độ luồng hình hiển thị; `Background analyses` và `Analysis ms/update` đo phần nhận diện riêng, không có nghĩa mọi khung đều được chạy đầy đủ mô hình. Bản theo dõi mới được thử trên webcam 640×480 có cửa sổ: 150 khung đạt 29,63 FPS; lượt kiểm tra 240 khung đạt 29,68 FPS. Trong lượt thứ hai, từ lần tìm thấy đầu tiên ở khung 150 đến khung 239 đều có khung nhận diện. Đây là thống kê sự có mặt của khung, không phải đánh giá tọa độ/khẩu trang bằng nhãn chuẩn. Tốc độ thực tế phụ thuộc camera và máy. Ảnh/Dataset vẫn phân tích đầy đủ; video dùng nhận diện định kỳ và tracking để phát nhanh hơn (xem mục video). Có thể giảm `--resize-width` để giảm tải thêm.

## Chuyển các file C++

| File C++ | Python tương ứng |
| --- | --- |
| `helper.h` | `helper.py`: đọc XML/ảnh, danh sách ảnh và metadata từ tên file |
| `maskdetection.h` | `maskdetection.py`: tiền xử lý, tìm mặt/mắt, phân đoạn da Cr và so sánh vùng mũi/miệng với phần trên mặt |
| `main.cpp` | `evaluation.py` và chế độ `main.py --dataset`: duyệt ảnh, đếm và xuất CSV |

`main.py` tích hợp webcam, ảnh và video. `realtime.py` chứa phần nhận diện nền, tìm mặt từ mắt và theo dõi cho webcam. `detectors.py` giữ adapter LBP/HOG; `utils.py` xử lý resize, vẽ khung và đo FPS. Các file C++ gốc được giữ để đối chiếu.

Ba header C++ được tham chiếu nhưng chưa có là `preprocessing.h`, `facedetection.h`, `postprocessing.h`. Các bước tương ứng được tái dựng trong Python; không thể khẳng định kết quả giống hệt bản C++ đầy đủ.

C++ còn tham chiếu `lbpcascade_frontalface_improved.xml` và các thư mục `Haarcascades`/`LBPcascades` chưa có. Python dùng `models/lbpcascade_frontalface.xml` hiện có, XML `haarcascade_eye_tree_eyeglasses.xml` bạn thêm, và các Haar XML đi kèm gói `opencv-python`.

Pipeline mặc định:

1. Resize, ảnh xám, cân bằng histogram cho LBP.
2. Tìm mặt LBP/HOG và bổ sung Haar; kiểm tra vùng mắt và hợp nhất khung trùng.
3. Tìm cặp mắt hợp lý để đề xuất mặt khi khẩu trang làm bộ phát hiện mặt bỏ sót.
4. Phân đoạn màu da YCrCb/Cr với Otsu và mẫu da thích nghi trên trán/cầu mũi, so sánh vùng mũi/miệng.
5. Tìm dấu hiệu cầu/gọng kính quanh mắt; kết quả kính là ước lượng.
6. Vẽ khung, hoặc ghi báo cáo CSV với dataset.

XML `haarcascade_eye_tree_eyeglasses.xml` là **bộ tìm mắt có hỗ trợ kính**, không phải bộ phân loại có/không có kính. Đây cũng là cách OpenCV sử dụng XML này trong [ví dụ phát hiện mặt và mắt](https://docs.opencv.org/4.12.0/db/d28/tutorial_cascade_classifier.html). Tìm được mắt không tự động tạo nhãn có kính.

## Dataset và giới hạn kết quả

Dataset có 200 ảnh và 215 khuôn mặt theo hậu tố `_count_N`. Nhãn mask và số mặt từ tên ảnh chỉ dùng trong báo cáo, không được truyền vào bộ phát hiện. Không huấn luyện bằng Dataset; thuật toán dùng các cascade có sẵn và quy tắc xử lý ảnh.

Báo cáo bản trước: `ko sử dung/artifacts/dataset_final.csv`. Báo cáo sau lọc nhận nhầm: `ko sử dung/artifacts/fp_dataset_final.csv`. Đối chiếu LBP đơn: `ko sử dung/artifacts/dataset_lbp_only.csv`. `ko sử dung/artifacts/validation.txt` ghi kết quả tổng hợp và kiểm thử.

| Chế độ | Số khung phát hiện | Ảnh có số khung bằng số mặt trong tên file | Tổng thiếu theo ảnh | Tổng dư theo ảnh |
| --- | --- | --- | --- | --- |
| LBP đơn | 174 | 141/200 | 52 | 11 |
| LBP + Haar + cặp mắt | 209 | 172/200 | 18 | 12 |

Thuật toán đã được phát triển và xem xét trên chính dataset này; đây không phải đánh giá trên tập kiểm tra độc lập.

CSV ghi số mặt kỳ vọng/phát hiện, số thiếu/dư, trạng thái mask và ước lượng kính. Chênh lệch số lượng không chứng minh khung đúng vị trí. Dataset không có tọa độ mặt hoặc nhãn kính nên không thể tính độ chính xác định vị hay độ chính xác kính. Thống kê phân loại trên ảnh một mặt chỉ xét các ảnh có đúng một khung và trạng thái mask xác định; không phải độ chính xác toàn dataset.

Có thể bỏ sót hoặc nhận nhầm khi mắt nhắm/bị tóc che, kính tối màu, mặt nghiêng/nhỏ, ánh sáng kém, ảnh đen trắng, râu hoặc khẩu trang gần màu da. Chưa có mô hình chuyên dụng được huấn luyện cho khẩu trang/kính. Chương trình không nhận dạng danh tính.

Ảnh mẫu: `ko sử dung/artifacts/mask_glasses.png` (kính + khẩu trang), `ko sử dung/artifacts/multiple_masks_detected.png` (ba người), `ko sử dung/artifacts/black_mask_detected.png` (khẩu trang tối).

## Cài đặt và kiểm thử

Đã dùng Python 3.12.10, OpenCV 4.12.0.88 và NumPy 2.2.6. Dùng OpenCV có GUI; bản headless không hỗ trợ cửa sổ camera.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m pip check
```

HOG đã được tích hợp từ mẫu trong thư mục `HOG` và kiểm thử với Dlib thật. `requirements.txt` cài `dlib-bin==20.0.1.post1` trên Windows, hoặc `dlib==20.0.1` trên hệ khác. Gói [dlib-bin trên PyPI](https://pypi.org/project/dlib-bin/20.0.1.post1/) cung cấp wheel cộng đồng cho Windows/Python 3.12 x64; trong môi trường hiện tại không cần build C++. Bản Dlib nguồn trên hệ khác vẫn có thể cần CMake và trình biên dịch. Không cần tải riêng mô hình mặt vì bộ frontal HOG có sẵn trong Dlib.

Đã đạt 44 bài unittest, gồm chuỗi đeo khẩu trang mô phỏng và kiểm tra giữ khung trên ảnh mặt đeo khẩu trang suốt 180 khung/6 giây khi không nhận diện lại. Có kiểm tra phục hồi khi mất điểm theo dõi, làm mượt kết quả nhảy tọa độ, kết quả đến chậm, nhiều người và bỏ khung khi mặt biến mất. Các kiểm tra hàng chờ, lỗi luồng, video AVI/MP4 và đường dẫn có dấu vẫn đạt. Bộ phát hiện ảnh/Dataset vẫn đạt các bài kiểm tra cũ; báo cáo 200 ảnh phía trên thuộc chế độ ảnh. Các bài tự động mock cửa sổ OpenCV; lượt webcam có cửa sổ được chạy riêng. Chưa có đánh giá độ chính xác trên video người thật đeo khẩu trang được gán nhãn.

Chi tiết kiểm tra bản theo dõi mới: `ko sử dung/artifacts/tracking_validation.txt`. Báo cáo tốc độ của bản trước: `ko sử dung/artifacts/webcam_validation.txt`.

XML và ảnh dùng đọc byte để hỗ trợ đường dẫn có dấu. Với video Windows có đường dẫn Unicode, chương trình tạo hard link đầu vào trong thư mục tạm ASCII (hoặc sao chép nếu khác ổ đĩa), ghi video tạm rồi chuyển về tên đích khi đóng writer. TEMP/TMP cần có đường dẫn ASCII. Tài nguyên camera/video được giải phóng khi kết thúc; video ghi dở có thể còn lại nếu quá trình gặp lỗi.


## False Positive update

The existing modules and asynchronous webcam design are retained. Eye cascades
no longer scan the entire scene: candidate head ROIs come from face detections
or bounded, textured skin components for masked-face recovery. These components
are proposals only; eyes verify them before a recovered face is emitted. Frontal
HOG/LBP/Haar detections provide the alternative when colour cues are unreliable.
Flat walls/slow illumination gradients, invalid aspect ratios, undersized boxes
and duplicate/nested boxes are filtered. Blue eye rectangles are rendered only
inside the upper part of an accepted face ROI.

LBP defaults to min-neighbors 4 (previously 3); scale-factor remains 1.1 and
min-size remains 24x24. Native HOG scores use threshold 0.15 without an extra
inference pass. No stricter colour gate or three-hit requirement is imposed on
all faces. Known-face visual tracking is retained to limit flicker.

At the time of the False Positive update, 35 tests passed, including wall/brick
negatives, eye ROI, drawing bounds, duplicate boxes and mask regressions. Dlib
was not installed at that stage. The HOG integration below now verifies real
Dlib execution as part of 44 passing tests.

Current webcam smoke run: 150 displayed frames, 27.33 FPS, 6.91 ms foreground
processing/frame, 36.67 ms/background analysis. Older recorded display runs were
about 29.7 FPS, but scene content was not identical; these are not controlled
benchmarks. The four fixed positive-image acquisition timings are recorded
before/after in ko sử dung/artifacts/fp_baseline.json and ko sử dung/artifacts/fp_positive_results.json.

On the 200-image dataset (215 expected faces), the final pipeline emits 194 boxes;
174 images have the expected count, summed deficits are 25 and extras are 4.
The previous pipeline emitted 209 boxes with 172 expected-count images,
18 deficits and 12 extras. Thus fewer surplus boxes comes with some additional
misses. Counts are not verified localisation precision/recall because face boxes
and eyewear labels are unavailable. The negative fixtures are procedural, not
labelled recordings of the user's actual wall/objects. Colour-based acquisition
can miss heavily colour-cast or monochrome masked faces unsupported by frontal
cascades; small/tilted/occluded faces can still be missed.

Detailed validation: ko sử dung/artifacts/fp_validation.txt. Original touched modules were
saved in ko sử dung/artifacts/fp_fix_backup before this update.

## Chạy HOG từ code mẫu

Chạy `main.py`, chọn **HOG (Dlib)** rồi nhấn **Bắt đầu**. Hoặc dùng lệnh:

```powershell
.\.venv\Scripts\python.exe main.py --method hog --source 0
.\.venv\Scripts\python.exe main.py --method hog --source video.mp4
.\.venv\Scripts\python.exe main.py --method hog --source "ko sử dung/Dataset/withoutmask/without_mask_100_count_1.jpg"

# HOG thuần, tương tự mẫu gốc; bỏ phần Haar/mắt hỗ trợ
.\.venv\Scripts\python.exe main.py --method hog --source 0 --faces-only

# Tìm mặt nhỏ hơn (tăng chi phí nhận diện)
.\.venv\Scripts\python.exe main.py --method hog --upsample 1 --hog-threshold 0.15

# Entry point trong thư mục mẫu cũng dùng pipeline của main
.\.venv\Scripts\python.exe "ko sử dung/HOG/opencv_webcam_face_detection.py"
```

`HOG/detector.py` giữ API `ObjectDetector` từ mẫu và bổ sung bộ mặt HOG mặc định.
`detectors.py` nạp adapter này; ảnh BGR được đổi sang RGB trước khi Dlib xử lý,
theo [ví dụ chính thức của Dlib](https://github.com/davisking/dlib/blob/master/python_examples/face_detector.py).
Điểm HOG được lọc bằng `--hog-threshold`, box được đổi về tọa độ chung rồi qua
bộ lọc hình dạng/NMS hiện có. HOG được gọi ngay từ lượt quét webcam đầu tiên.

Chế độ mặc định kết hợp HOG với hỗ trợ Haar/ROI mắt để giữ khả năng tìm mặt
đeo kính/khẩu trang; đây không phải mọi kết quả đều do HOG thuần tìm ra.
`--faces-only` chạy riêng HOG, bỏ phần phân tích và Haar/mắt hỗ trợ. Cả chế độ
webcam/video xem trực tiếp và `--faces-only` đều dùng nhận diện nền và theo dõi;
ảnh/Dataset vẫn phân tích từng ảnh. HOG frontal có thể bỏ sót mặt bị
che, mặt nhỏ hoặc nghiêng mạnh; tăng upsample không bảo đảm giải quyết hết.

File `ko sử dung/HOG/thieves.svm` được giữ nguyên. API `ObjectDetector(loadPath=...)` đã được
thử nạp/chạy SVM, kể cả đường dẫn tiếng Việt, nhưng ứng dụng dùng bộ mặt dựng
sẵn theo mẫu webcam. Không tự coi mô hình SVM chưa rõ nhãn huấn luyện là bộ
phát hiện mặt chung.

Đã đạt **44 kiểm thử**, gồm Dlib thật, đối chiếu với mẫu native, RGB, score,
nạp SVM, video, nền âm tính và hồi quy LBP/khẩu trang. Webcam HOG mặc định chạy
150 khung có cửa sổ đạt **27,80 FPS**, 53 lượt nhận diện nền với trung bình
40,48 ms/lượt trên máy này. Đây là tốc độ hiển thị; nhận diện chạy riêng và
không có cam kết tốc độ/độ chính xác trên mọi máy. Chi tiết: `ko sử dung/artifacts/hog_validation.txt`.

## LBP chính diện, nghiêng và mặt ngang trái/phải

Chạy `main.py`, chọn **LBP** rồi nhấn **Bắt đầu**.
Các góc nghiêng và mặt ngang được bật sẵn cho webcam, ảnh và video; HOG vẫn dùng pipeline riêng.

```powershell
.\.venv\Scripts\python.exe main.py --method lbp --source 0

# Tắt các lượt quét nghiêng/mặt ngang để so sánh với bộ chính diện trước đây
.\.venv\Scripts\python.exe main.py --method lbp --source 0 --frontal-only

# Chạy trực tiếp entry point trong thư mục mẫu
.\.venv\Scripts\python.exe "ko sử dung/LBP mat ngang/FaceDet.py"
```

`LBP mat ngang/lbpcascade_profileface.xml` là cascade LBP cửa sổ 20×34
cho mặt quay sang phải, theo chú thích trong XML. Chương trình quét thêm ảnh
lật ngang để tìm hướng còn lại và đổi tọa độ khung về ảnh gốc, kể cả khi quét
trong một vùng mặt đã theo dõi. Model này hỗ trợ **quay mặt sang bên**. Bản hiện
tại bổ sung xoay ảnh để hỗ trợ cả đầu nghiêng trong mặt phẳng ảnh như mô tả bên dưới.

Khung mặt ngang phải qua kiểm tra kích thước, tỷ lệ, chi tiết ảnh và có ít
nhất một mắt hợp lệ hoặc được cascade Haar mặt ngang xác nhận độc lập.
Không bắt buộc hai mắt như mặt chính diện. Các khung trùng với mặt đã có,
kể cả khung lệch nhưng dùng chung một mắt, được loại bỏ. Mắt chỉ được tìm
trong phần trên của vùng mặt đề xuất. Không quét mắt trên toàn cảnh.

Webcam giữ luồng nhận diện nền và optical flow hiện có; quét toàn cảnh trên
ảnh thu nhỏ và làm mới mặt ngang trong vùng theo dõi. Không thêm chữ vào ảnh.
Phân tích khẩu trang/kính chính diện được giữ nguyên; với mặt ngang, hai
thuộc tính này để `Unknown` vì quy tắc chính diện không phù hợp cho góc này
(khung thường có màu vàng).

`FaceDet.py` trong thư mục mẫu đã chuyển sang Python 3/OpenCV 4 và gọi pipeline
của `main.py`, thay các đường dẫn máy cũ và API `cv2.cv`. Bản mẫu ban đầu được
giữ tại `ko sử dung/artifacts/profile_reference/FaceDet_legacy.py`.

Lượt webcam 640×480 của bản chỉ bổ sung mặt ngang trước đây đạt **27,96 FPS** cho 180 khung,
63 lượt nhận diện nền, trung bình 48,40 ms/lượt. Đây là FPS hiển thị trên máy
hiện tại, không phải số lần chạy toàn bộ mô hình mỗi giây. Đã đạt **55 kiểm thử**,
bao gồm
XML thật, tọa độ hai hướng/ROI, trường hợp chỉ thấy một mắt, loại khung trùng,
chuyển lại chính diện và hồi quy khẩu trang/HOG. Dataset hiện có không cung cấp
nhãn góc mặt hoặc bounding box chuẩn; chưa đánh giá định lượng độ chính xác
trên video mặt ngang có nhãn. Chi tiết: `ko sử dung/artifacts/lbp_profile_validation.txt`.

Báo cáo bản trước `ko sử dung/artifacts/lbp_profile_dataset_final.csv`: 200 ảnh không lỗi,
194 khung, 174 ảnh đúng số lượng, tổng thiếu 25 và dư 4 theo nhãn tên file;
các số lượng này bằng bản trước khi thêm mặt ngang. Đây không phải phép đo
độ chính xác định vị hoặc khả năng nhận diện mặt ngang.

### Quét các góc 0°, ±15°, ±30°, ±45°

Tham khảo cách nhớ hướng mặt `lastface` và quét profile trên ảnh gốc/lật trong
[JennaSys/facetrack](https://github.com/JennaSys/facetrack/blob/master/facetrack2.py).
Mẫu đó không có sẵn phần quét bảy góc; phần xoay ảnh và đổi tọa độ được bổ sung
trong `detectors.py`. XML đang dùng có nội dung mô hình tương đương
[LBP Profile Face của OpenCV](https://github.com/opencv/opencv/blob/4.x/data/lbpcascades/lbpcascade_profileface.xml).

Bộ chính diện 0° được giữ nguyên. Các lượt bổ sung dùng LBP frontal và LBP
profile hai hướng ở các góc còn lại. Canvas xoay được mở rộng để không cắt
mặt; bốn góc khung và khung mắt được đổi ngược qua phép xoay, tỷ lệ resize và
độ lệch ROI về frame gốc. Loại khung nằm chủ yếu trên vùng đệm, thiếu chi tiết,
sai hình học hoặc thiếu bằng chứng mắt/cascade xác nhận. NMS ưu tiên cặp mắt
hợp lệ và điểm mô hình, loại các khung trùng giữa nhiều góc.

Mặt đeo khẩu trang còn được tìm từ cặp mắt trong các vùng đầu hợp lệ đã xoay,
không quét mắt trên toàn cảnh. Phần quét nghiêng dùng CLAHE riêng để nền đệm
không làm lệch tương phản. Trước khi chạy quy tắc kính/khẩu trang cũ, vùng mặt
nghiêng được đưa về tư thế thẳng. Mặt quay ngang chỉ lộ một mắt vẫn để thuộc
tính `Unknown`; nhãn kính/khẩu trang là ước lượng, chưa phải mô hình phân loại chuyên dụng.

Webcam ưu tiên góc vừa nhận diện trong ROI của mặt đã theo dõi, chia quét toàn
cảnh thành ba nhóm `(0, +15, -15)`, `(0, +30, -30)`, `(0, +45, -45)` qua các lượt
nhận diện nền. Ảnh tĩnh quét đủ bảy góc; video dùng lịch quét nền và tracking
như webcam (xem mục video).
Ảnh quét nghiêng giới hạn 400 pixel chiều rộng, 480 pixel chiều cao, giữ tỷ lệ.
Theo dõi LBP giữ bốn góc vùng mặt thay vì liên tục xoay khung bao chữ nhật, để
tránh khung phình dần khi đầu xoay. HOG và giao diện không chữ trên ảnh được giữ nguyên.

Đã đạt **64 kiểm thử**, gồm cascade thật trên hai ảnh khuôn mặt xoay ở cả sáu
góc khác 0°, kính/khẩu trang, tọa độ ROI/resize, vùng đệm, NMS, lịch quét webcam
và khung theo dõi khi xoay nhiều lần. Trên hai ảnh ví dụ xoay bảy góc, bản trước
tìm được khung ở 4/14 trường hợp, bản mới tìm được 14/14; đây là kiểm tra giới
hạn trên ảnh xoay nhân tạo, không đại diện độ chính xác video nghiêng thực tế.
Xem `ko sử dung/artifacts/rotation_results.jpg` và chạy lại bằng `ko sử dung/artifacts/check_rotation.py`.

Dataset 200 ảnh: **203 khung**, **181 ảnh đúng số lượng**, tổng thiếu **16**, dư
**4**, không lỗi xử lý (`ko sử dung/artifacts/lbp_rotation_dataset.csv`). Bản trước lần lượt
là 194, 174, 25, 4. Đã xem các khung mới trong `ko sử dung/artifacts/rotation_new_faces.jpg`;
dataset vẫn không có nhãn tọa độ/góc mặt để tính precision/recall chuẩn.
Chi tiết kiểm tra và FPS: `ko sử dung/artifacts/lbp_rotation_validation.txt`.

Webcam 640×480 của bản quét nghiêng: 180 khung đạt **27,93 FPS hiển thị**,
26 lượt phân tích nền, trung bình **224,49 ms/lượt**. Quét nhiều góc tăng thời
gian phân tích; optical flow và luồng hình không phải chờ mỗi lượt quét này.
Đây là lượt đo trên máy hiện tại, không phải cam kết tốc độ trên mọi máy hoặc
đánh giá độ chính xác trên video mặt nghiêng thật có nhãn.

## Mở webcam nhanh và thông số so sánh

Chạy `main.py` và nhấn **Bắt đầu** như trước. Trên Windows, chương trình ưu tiên
DirectShow; nếu không mở/đọc được hình thì giải phóng camera và thử backend mặc
định. Không đặt lại độ phân giải/FPS nếu camera đã ở chế độ 640×480/30 FPS.
Các thư viện được nạp nền lúc cửa sổ lựa chọn mở; camera chỉ bật khi nhấn Bắt đầu.

Khung hình webcam đầu tiên được hiển thị trước khi gửi việc tải mô hình/nhận diện
sang worker. Trong lúc mô hình tải, bảng ghi `loading...`; hình webcam vẫn tiếp
tục chạy. Cơ chế này áp dụng cho LBP, HOG và cả tùy chọn `--faces-only`.

Bảng ba dòng góc trên trái gồm:

- **LBP/HOG, FPS**: phương pháp và tốc độ luồng hình, có tracking giữa các lượt nhận diện.
- **Analysis (ms), Faces**: thời gian trung bình 20 lượt phân tích nền gần nhất, và số khung mặt đang hiển thị. Thời gian này không gồm tải mô hình, không phải độ trễ từ camera đến màn hình; với chế độ mặc định nó gồm cả các bước hỗ trợ/theo dõi mắt.
- **Độ phân giải, Start (s)**: kích thước ảnh đang xử lý và thời gian từ lúc bắt đầu chạy nguồn đến khung hình đầu tiên. Start xuất hiện từ khung kế tiếp sau khi đã đo xong lần hiển thị đầu.

Để so sánh công bằng, giữ cùng camera, kích thước, ánh sáng, người/vật trong cảnh
và tùy chọn phân tích. FPS hiển thị tương tự nhau vẫn có thể đi kèm thời gian
phân tích khác nhau. Không có nhãn chữ trên từng khuôn mặt; bảng chỉ xuất hiện
trên webcam/video, không thêm vào ảnh/Dataset.

Kiểm tra backend trên máy hiện tại: mặc định mất khoảng 2,38 giây tới hình đầu,
DirectShow khoảng 0,64 giây (chưa tính giao diện/mô hình). Lượt chạy ứng dụng với
cửa sổ thật: LBP hiện ảnh sau 0,70 giây, HOG 0,68 giây; 180 khung lần lượt đạt
30,00 và 28,26 FPS. Các lượt chạy khác cảnh/thời điểm nên không phải benchmark
độ chính xác hay so sánh tốc độ mô hình có kiểm soát. Camera/driver khác có thể
khởi động lâu hơn. Chi tiết: `ko sử dung/artifacts/webcam_startup_validation.txt`.

Đã kiểm tra thêm đúng luồng cửa sổ chọn → **Bắt đầu**: ảnh webcam xuất hiện
sau khoảng **0,80 giây với LBP**, **0,56 giây với HOG** trên máy này. Đạt **72
kiểm thử**, gồm mở camera dự phòng, đóng tài nguyên, tải mô hình nền, thay khung
chờ mới nhất và bảng thông số; các kiểm thử HOG/LBP/kính/khẩu trang trước đó vẫn đạt.

## Phát video nhanh và bảng thông số

Chọn video bằng **Chọn file**, chọn **LBP** hoặc **HOG**, rồi **Bắt đầu** như trước.
Video xem trực tiếp dùng cùng cơ chế nhận diện nền và optical flow của webcam,
thay vì chờ toàn bộ cascade/HOG hoàn thành ở từng khung. Nhịp phát được canh theo
FPS gốc trong metadata. Nếu bị trễ, chương trình bỏ các khung xem đã quá hạn để
theo kịp thời gian video; không tích hàng đợi ảnh cũ. Console ghi số khung đã bỏ.
Nếu metadata FPS không hợp lệ, dùng 25 FPS.

Bảng góc trên trái giữ ba dòng: phương pháp và **FPS hiển thị** (kèm `src` là FPS
gốc), **Analysis ms / Faces**, rồi **độ phân giải / thời gian video hiện tại và
tổng thời lượng**. Chưa có kết quả phân tích thì hiển thị `loading...`/`--`, không
đưa ra số thời gian giả. Khung mặt/mắt vẫn không gắn chữ.

Khi dùng `--output` hoặc `--headless`, chương trình giữ mọi khung nguồn, lấy mẫu
nhận diện khoảng mỗi 0,15 giây **thời gian video** và tracking ở các khung giữa.
Không để vòng đọc file chạy nhanh vượt worker khiến file xuất không có kết quả.
File xuất giữ FPS gốc và đủ khung; có thể tốn thời gian tạo file trên CPU chậm.
FPS ghi trong bảng của file xuất là tốc độ xử lý lúc tạo file, còn `src` là FPS
phát của file. Cách này không chạy lại toàn bộ mô hình ở mọi khung; đối tượng chỉ
thoáng qua giữa hai lượt quét có thể bị bỏ sót. Thuật toán HOG, LBP nhiều góc,
kính/khẩu trang và cách xử lý ảnh/Dataset được giữ lại.

Thử clip 640×480, 30 FPS, 4 giây, ghép chuyển động từ ảnh có sẵn trong Dataset:
LBP hiển thị **29,37 FPS**, HOG **26,89 FPS**, toàn clip hoàn thành trong khoảng
**4,20 / 4,09 giây** kể cả khởi động và dọn tài nguyên. Bản cũ chạy 30 khung đầu
đạt **2,17 / 7,90 FPS**. Đây là lượt thử chức năng trên clip tổng hợp, không phải
benchmark độ chính xác hoặc so sánh thuật toán cùng tập khung được phân tích.

File xuất thử giữ **120 khung, 30 FPS, 640×480**. Đã đạt **81 kiểm thử**, gồm
canh nhịp phát, bỏ khung xem khi trễ, EOF, metadata thiếu, nhận diện theo thời
gian video, đường dẫn có dấu và giữ số khung/FPS/khung mặt trong MP4 xuất.
Chi tiết: `ko sử dung/artifacts/video_playback_validation.txt`.

## Mặt nhỏ, thiếu sáng và chuyển động trong video thực tế

Các tối ưu này tự bật cho file video. Ảnh hiển thị vẫn theo `--resize-width`
(mặc định 640), nhưng bộ nhận diện lấy ảnh riêng từ frame gốc, mặc định rộng
**960 pixel**, giữ tỷ lệ. Ảnh chi tiết chỉ được resize khi worker thực sự dùng,
không resize hai lần từ ảnh 4K ở mọi khung. Mắt, khung mặt và bốn góc vùng mặt
nghiêng được đổi về đúng tọa độ ảnh hiển thị.

Lượt quét chi tiết chạy định kỳ với mục tiêu **0,6 giây** khi worker sẵn sàng,
và được yêu cầu sớm khi mất dấu. HOG dùng tối thiểu một lần upsample ở lượt
tìm mặt nhỏ, đúng cơ chế trong [ví dụ HOG của Dlib](https://dlib.net/face_detector.py.html).
LBP vẫn dùng cascade riêng, quét nhiều tỷ lệ với scale factor tối đa 1,08 ở
lượt chi tiết. Các lượt quét góc nghiêng/profile và ROI trước đó được giữ lại.
Không gọi LBP thay cho HOG hoặc ngược lại, không thêm CNN/YOLO và không huấn luyện.
Chế độ mặc định vẫn có Haar/mắt hỗ trợ khẩu trang như trước; `--faces-only`
bỏ phần phân tích thuộc tính và hỗ trợ này.

[CLAHE](https://docs.opencv.org/4.12.0/d6/db6/classcv_1_1CLAHE.html) được áp dụng
trên độ sáng cho ảnh nhận diện, giữ thành phần màu. Không dùng màu da làm điều
kiện loại khuôn mặt do HOG/LBP tìm thấy. Các ngưỡng màu còn lại chỉ đề xuất ROI
phục hồi khẩu trang; video dùng ngưỡng sáng thấp hơn và tỷ lệ RGB thay vì mức
chênh lệch tuyệt đối. Kính/khẩu trang vẫn phân tích trên màu gốc, không lấy màu
đã tăng tương phản để suy ra trạng thái.

Mặt nhỏ được tìm mắt trên ROI phóng to có giới hạn. Khung LBP/Haar nhỏ hoặc yếu
cần bằng chứng độc lập: ít nhất một mắt phù hợp và cascade xác nhận, hoặc cặp
mắt được kiểm tra chéo; không bắt buộc mọi mặt nhỏ phải có đủ hai cửa sổ mắt.
Điều này cũng ngăn CLAHE làm tăng khung giả trên rèm/hoa văn. Không tìm mắt trên
toàn cảnh. Các khung mặt nhỏ đến khoảng 12 pixel trên ảnh hiển thị có thể được
theo dõi nếu vẫn có đủ chi tiết; không có nghĩa mô hình phát hiện được mọi mặt
12 pixel trong ảnh đầu vào.

Tracking dùng chung lượt optical flow cho nhiều mặt, bổ sung vận tốc để tìm lại
ROI khi di chuyển nhanh, giới hạn kích thước tìm template và giữ hình học bốn
góc để tránh khung phình dần. Cặp mắt nhỏ không còn kéo khung mặt native co lại.
Kết quả nhận diện đến chậm được dùng đến 2,5 giây nếu hình ảnh hiện tại còn xác
nhận được; ảnh không khớp thì bỏ, không giữ khung cũ vô hạn. Video dùng tối đa
hai luồng OpenCV cho mỗi phép xử lý để giảm tranh chấp với decode/UI, rồi trả
lại cấu hình luồng cũ khi đóng nguồn. Worker giữ lịch sử ảnh xám ngắn, tối đa
khoảng 24 MiB, để đưa khung nhận diện chậm qua chuyển động trung gian trước khi
trả về UI. Không nhảy trực tiếp từ ảnh cũ sang ảnh hiện tại khi người nhảy múa.
Các góc LBP được tiến lịch theo lượt quét thực tế để quét mặt nhỏ không làm mất
các góc ±15°, ±30°, ±45°; video nghiêng 45° kèm khẩu trang có kiểm tra riêng.

```powershell
# Mặc định, không cần đổi cách chọn video trong giao diện
.\.venv\Scripts\python.exe main.py --method lbp --source "video test/7550663-hd_1920_1080_30fps.mp4"

# Có thể tăng ảnh nhận diện nếu máy đủ mạnh; ảnh hiển thị vẫn rộng 640
.\.venv\Scripts\python.exe main.py --method hog --source "video test/7506878-uhd_3840_2160_25fps.mp4" --video-detect-width 1280

# Điều chỉnh chu kỳ quét lại (mục tiêu, thời gian thực còn phụ thuộc lượt xử lý)
.\.venv\Scripts\python.exe main.py --source video.mp4 --redetect-interval 0.8
```

Đã kiểm tra trực tiếp **10 video HD/4K trong `video test`**, lấy 3 ảnh mốc/video,
và đo phát video có cửa sổ trên cảnh nhảy múa, nhóm nhiều người, thiếu sáng,
khẩu trang. Có thêm đối chiếu 11 ảnh mốc với 38 khung tham chiếu thô đã kiểm tra
bằng hình ảnh: số khung khớp tăng **LBP 11 → 28**, **HOG 10 → 30**; khung không
khớp tham chiếu giảm **1 → 0** trong tập ảnh này. Đây là khung tham chiếu có
hỗ trợ từ mô hình, dùng ngưỡng IoU 0,3, không phải tập nhãn kiểm định độc lập
hoặc độ chính xác toàn bộ video. Các video này cũng được dùng để chỉnh tham số.

Đã đạt **99 kiểm thử**, gồm ảnh nhỏ/thiếu sáng, ROI đa độ phân giải, ảnh gốc cho
phân tích khẩu trang, tracking nhanh, kết quả trễ, nhiều mặt, cảnh phòng trống,
và các hồi quy kính/khẩu trang/profile/HOG/LBP trước đó. Số đo FPS từng clip,
hình minh họa và giới hạn còn lại: `ko sử dung/artifacts/video_robustness_validation.txt`.
Mặt quay ngang sâu, bị che phần lớn, nhòe chuyển động hoặc quá ít pixel vẫn có
thể bỏ sót; các cảnh bác sĩ đeo khẩu trang/mũ trong clip `4976872` còn khó.

FPS hiển thị đo trong lượt chạy thực tế cuối trên máy hiện tại:

| Clip | LBP trước → sau | HOG trước → sau |
| --- | --- | --- |
| `7550663` — nhảy múa, HD 30 FPS | 29,47 → 29,75 | 27,33 → 27,50 |
| `7506878` — nhóm người, 4K 25 FPS | 9,66 → 22,97 | 13,57 → 20,61 |
| `7192639` — thiếu sáng, 4K 25 FPS | 14,23 → 22,61 | 9,98 → 22,01 |
| `8689827` — khẩu trang, 4K 25 FPS | 14,83 → 23,33 | 16,03 → 21,27 |

Đây là FPS luồng hình, không phải số lần chạy toàn bộ mô hình/giây. Các lượt
dùng cùng nguồn và giới hạn khung hiển thị; việc bỏ khung khi trễ khiến tập khung
nguồn quan sát được khác nhau. Không dùng bảng này để suy ra độ chính xác hoặc
tốc độ riêng của classifier. CSV đầy đủ: `ko sử dung/artifacts/video_robustness_fps.csv`.

## Sửa khung webcam từ các ảnh trong `lỗi`

Khung mặt được cập nhật bằng optical flow và kết quả phát hiện mặt, thay vì liên tục suy lại kích thước từ khoảng cách giữa hai ô mắt. Tìm mắt trong vùng đầu đã biết chỉ cập nhật mắt/khẩu trang/kính; các ô quá lớn, nằm ở má, áo hoặc ngoài đầu bị lọc theo tọa độ khuôn mặt. Mặt mới chỉ tìm từ mắt cần được kiểm tra lại bằng hai cascade mắt. Tracking có giới hạn tích lũy thay đổi tỉ lệ, và kết quả mặt gốc có thể sửa lại một khung cũ đã co vào vùng mũi.

Webcam quét mặt ở độ phân giải hiển thị và chỉ thử lại ở 400px khi lượt đầu bỏ sót. HOG có thêm lượt CLAHE khi chưa tìm được mặt bằng HOG, và quét góc xoay theo từng lượt khi chưa có mặt; vẫn dùng Dlib HOG. LBP giữ các cascade và quét mặt nghiêng riêng. Các quyết định khẩu trang/kính tiếp tục đọc ảnh BGR gốc. Luồng nền giữ kết quả dương tính chưa được giao cho cửa sổ, tránh lượt kiểm tra rỗng ghi đè quá nhanh. Webcam cũng giới hạn số luồng OpenCV như video để giảm tranh chấp CPU với luồng hiển thị.

Kiểm tra: 126 bài unittest, 111 đạt và 15 bỏ qua vì ảnh Dataset/SVM/launcher tham khảo cũ không còn trong thư mục dự án. Các bài mới gồm phát hiện hai người trên ảnh lỗi, chuyển sang khẩu trang mô phỏng, HOG xoay đầu đeo kính, lọc mắt sai, giới hạn phình khung và tình huống ghi đè kết quả giữa hai luồng. Phát lại ảnh 640×480 qua luồng webcam ở đầu vào 30 FPS giữ được nhịp vòng lặp khoảng 30 FPS; đây không phải đo webcam trực tiếp hoặc tốc độ chạy toàn bộ detector mỗi khung.

Giới hạn còn lại: LBP vẫn chưa tìm được mặt trong hai ảnh nghiêng mạnh đeo kính `08bf...` và `8aa4...`; HOG đã phục hồi được hai trường hợp này. Cả hai vẫn bỏ sót ảnh ngửa đầu mạnh `d37d...`. Các ảnh chụp có sẵn chữ/khung vẽ nên chỉ được dùng cho kiểm tra hồi quy, không phải bộ nhãn để tính độ chính xác. Chưa kiểm chứng bằng video webcam liên tục của các tư thế này. Nhật ký và kết quả đo ở `.logs/webcam-fix`.

Khung LBP khi nghiêng đầu dùng bốn góc thực của mặt để vẽ khung xoay. Bước làm mượt nội suy tâm, kích thước theo trục đầu và góc xoay để tránh phình khung khi chuyển giữa nghiêng/chính diện; chế độ chỉ tìm mặt cũng giữ các góc này. Đã kiểm thử diện tích khung qua các góc ±15°, ±30°, ±45° và chuyển góc liên tiếp. Cách vẽ HOG được giữ nguyên.

Với LBP, góc lệch dưới 8° được hiển thị bằng khung đứng thẳng, giữ kích thước riêng của đầu để tránh xoay theo nhiễu optical flow. Viền khung dùng khử răng cưa và tọa độ dưới pixel; các góc nghiêng rõ vẫn dùng khung xoay gọn theo mặt.

Tracking webcam LBP có thêm mẫu vùng trên mặt được chuẩn hóa theo góc đầu, tách khỏi template thích nghi. Khi khung trôi sang áo, template thích nghi ngừng cập nhật và khung mất xác minh quá 1,25 giây sẽ bị loại. Khi phát hiện lại mặt gần khung cũ, hệ thống đối chiếu mẫu gốc để loại khung trùng bị trôi hoặc đặt lại vị trí khung ngay. Cập nhật chỉ từ mắt được đánh dấu để không tự thay mẫu gốc hoặc tạo lại track đã bị loại. Kiểm thử gồm khung trôi xuống áo rồi trở về, hai mặt thật gần nhau, khẩu trang mô phỏng và góc xoay ±30°/±45°. Chính sách tracking HOG giữ nguyên.
