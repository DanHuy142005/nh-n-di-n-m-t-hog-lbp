# Face Studio – Phát hiện khuôn mặt bằng HOG và LBP

Face Studio là chương trình tìm vị trí khuôn mặt trong ảnh, video hoặc webcam. Chương trình vẽ khung quanh từng mặt, đếm số mặt trong khung hình và cho phép xem kết quả của HOG và LBP cạnh nhau trên cùng một video.

Mỗi chế độ HOG hoặc LBP mặc định dùng hai model SVM trong `models/experiment/face_knn_svm_experiment.joblib` để dự đoán kính và khẩu trang riêng rồi ghép thành **Normal**, **Glasses**, **Mask** hoặc **Mask + Glasses**. Chương trình cắt mặt từ frame gốc và xử lý hai vùng như trong `Face_Classification_KNN_SVM_Experiment.ipynb`. Sau lần dự đoán đầu, mỗi thuộc tính chỉ đổi khi có ít nhất ba phiếu đồng ý trong năm lần lấy mẫu gần nhất của cùng khuôn mặt. Mặt nhỏ, mờ hoặc bị cắt nhiều chỉ hiện viền. Để chạy model KNN của cùng thí nghiệm, thêm `--classifier knn` vào lệnh `python main.py --source ... --method hog` hoặc dùng `--method lbp`.

Để kiểm tra dự đoán, bật **Debug Classification** trước khi chạy video hoặc webcam. Cửa sổ riêng hiển thị ảnh mặt nguồn, hai vùng đưa vào model, điểm quyết định SVM (`decision_function`) cho từng thuộc tính và nhãn sau biểu quyết. Điểm dương nghiêng về có, điểm âm nghiêng về không. Khi so sánh hai phương pháp, chọn tab HOG hoặc LBP để xem từng bên.

## Dàn ý PowerPoint

| Slide | Tiêu đề | Nội dung đưa lên slide |
| --- | --- | --- |
| 1 | Giới thiệu đề tài | Tên đề tài, thành viên và một ảnh Face Studio đang vẽ khung quanh mặt. |
| 2 | Mục tiêu và chức năng | Tìm mặt, đếm mặt, so sánh hai phương pháp, lưu video có thể làm mờ mặt. |
| 3 | Quy trình xử lý | Sơ đồ từ video hoặc webcam đến khung đánh dấu và kết quả lưu. |
| 4 | HOG hoạt động thế nào? | Minh họa bằng một vùng ảnh chuyển từ tối sang sáng và các nét quanh mắt, mũi. |
| 5 | LBP hoạt động thế nào? | Dùng bảng 3 × 3 và ví dụ chuyển độ sáng thành dãy 0, 1. |
| 6 | Trình diễn chương trình | Mở clip mẫu, bấm **So sánh HOG/LBP…**, rồi tạm dừng ở cùng một khung hình. |
| 7 | Kết quả thử nghiệm | Đưa bảng kết quả hai clip và giải thích FPS, ms/frame. |
| 8 | Kết luận và giới hạn | Nêu chức năng đã làm được, tình huống dễ bỏ sót mặt và cách đánh giá trên nhiều video hơn. |

## 1. Mục tiêu của đề tài

- Tìm và đánh dấu khuôn mặt trong từng khung hình. Khung hình, hay *frame*, là một ảnh trong chuỗi ảnh tạo thành video.
- Chạy HOG và LBP trên cùng cảnh để quan sát hai phương pháp tìm được mặt nào và mất bao lâu để xử lý.
- Lưu MP4 kết quả. Người dùng có thể bật làm mờ các vùng mặt đã phát hiện.

Chương trình viết bằng Python và chạy trên CPU của máy. Phần phát hiện mặt sử dụng bộ dò có sẵn của Dlib và OpenCV.

## 2. Quy trình xử lý

```text
Ảnh, video hoặc webcam → Lấy khung hình → Tìm vùng có khuôn mặt bằng HOG hoặc LBP
  → Cập nhật vị trí giữa các khung → Vẽ khung, đếm mặt → Hiển thị hoặc lưu kết quả
```

Khi phát video, chương trình theo dõi sự dịch chuyển của các điểm ảnh giữa hai khung liên tiếp để cập nhật vị trí mặt. Chương trình cũng dò lại định kỳ để tìm người mới xuất hiện hoặc tìm lại mặt đã mất dấu. Cách kết hợp này giúp khung bám theo chuyển động ổn định hơn. Các lượt dò bổ sung có thể dùng vùng mắt hoặc quét ở góc khác để hỗ trợ khi mặt quay ngang, nghiêng hoặc bị che một phần.

## 3. HOG – Dùng hướng thay đổi độ sáng

**HOG** là viết tắt của *Histogram of Oriented Gradients*. Hướng thay đổi độ sáng cho biết ảnh sáng dần về phía nào. Ví dụ, một vùng tối bên trái và sáng bên phải có độ sáng tăng về phía phải.

1. Chia vùng ảnh đang xét thành các ô nhỏ.
2. Trong mỗi ô, tính hướng và mức thay đổi độ sáng. Gom các hướng tương tự vào cùng một nhóm, tạo thành bảng thống kê hướng.
3. Điều chỉnh các bảng thống kê theo độ tương phản của vùng xung quanh. Ghép kết quả của các ô để mô tả sự sắp xếp của các đường nét. [Bài báo của Dalal và Triggs, 2005](https://cs.brown.edu/courses/cs143/2013/proj4/papers/dalal_triggs_cvpr_2005.pdf)
4. Bộ dò có sẵn của Dlib dùng thông tin đó để chấm điểm một vùng có giống khuôn mặt hay không. Nó quét qua nhiều vị trí và kích thước để xét các mặt lớn và nhỏ trong ảnh. [Ví dụ phát hiện mặt của Dlib](https://github.com/davisking/dlib/blob/master/python_examples/face_detector.py)

Để giải thích khi trình bày, có thể chỉ vào lông mày, cạnh mũi và miệng. Những nơi sáng tối thay đổi rõ tạo thành các nét có hướng khác nhau. Cách các nét đó sắp xếp giúp bộ dò tìm vùng có dạng khuôn mặt.

## 4. LBP – So sánh độ sáng với vùng xung quanh

**LBP** là viết tắt của *Local Binary Patterns*. Trong ví dụ đơn giản, lấy một điểm ảnh ở giữa rồi so độ sáng của tám điểm xung quanh với nó. Điểm sáng bằng hoặc hơn điểm giữa được ghi là **1**. Điểm tối hơn được ghi là **0**. Dãy số ghi lại cách các điểm sáng và tối nằm cạnh nhau. [Bài báo của Ojala, Pietikäinen và Mäenpää, 2002](https://dev.ipol.im/~reyotero/bib/bib_all/2002_Ojala_Pietakainen_multiresolution_texture_classification.pdf)

```text
Độ sáng           Kết quả so sánh với 50
40  55  60             0   1   1
30  50  65             0   –   1
45  52  70             0   1   1
```

Đọc từ góc trên trái theo chiều kim đồng hồ, ta được `01111100`. Một dãy như vậy mô tả một vùng rất nhỏ. Trong Face Studio, bộ dò LBP của OpenCV áp dụng ý tưởng này cho các ô ảnh nhỏ. Nó kiểm tra nhiều mẫu theo từng vòng để sớm loại các vùng ít có khả năng là mặt. [Mã tính đặc trưng LBP của OpenCV](https://github.com/opencv/opencv/blob/4.13.0/modules/objdetect/src/cascadedetect.hpp)

## 5. Trình diễn Face Studio

| Vùng giao diện | Nội dung |
| --- | --- |
| Bên trái | Chọn LBP hoặc HOG (Dlib), bật làm mờ mặt trong MP4, lưu video hoặc chạy so sánh. |
| Ở giữa | Xem webcam hoặc video. Với video gốc và video kết quả, có thể phát, tạm dừng và kéo thanh tua. Khi so sánh, hai kết quả dùng cùng vị trí phát. |
| Bên phải | Xem định dạng, độ phân giải, FPS gốc, thời lượng, tổng số frame, số frame đã xử lý và thuật toán. |
| Dưới video | Xem số mặt của frame hiện tại, FPS xử lý trung bình và mili giây xử lý mỗi frame. FPS xử lý và ms/frame cập nhật mỗi giây trong lúc xử lý. |

1. Nhấp đúp `run.bat` để mở Face Studio trên Windows.
2. Bấm **Chọn file** và mở [clip mẫu 5199637](video%20test/5199637-uhd_3840_2160_25fps.mp4).
3. Bấm **So sánh HOG/LBP…** và chọn thư mục lưu. Khi phân tích xong, tạm dừng hoặc tua tới một đoạn để đối chiếu hai bên.
4. Để lưu theo một phương pháp, chọn LBP hoặc HOG, bật **Làm mờ mặt trong MP4** nếu cần, rồi bấm **Lưu video kết quả…**. Thư mục `face-session-…` chứa một MP4 khi lưu theo một phương pháp hoặc hai MP4 khi so sánh. Video xuất chứa phần hình.

Để xem khung nhận diện trực tiếp, chọn một phương pháp và bấm **Bắt đầu**. Với webcam mặc định, nhập `0` ở ô **Nguồn** trước khi bấm. Dùng **Dừng video** hoặc **Dừng webcam** để kết thúc chế độ xem trực tiếp.

## 6. Kết quả thử nghiệm

Lần kiểm tra ngày 01/12/2026 dùng **36 khung hình đầu của mỗi clip**. Hai clip đều có độ phân giải 3840 × 2160 và tốc độ nguồn 25 FPS. Cột cuối ghi thời gian điển hình (trung vị) của bốn lượt chạy HOG và LBP đồng thời, gồm đọc video, phân tích và ghi kết quả.

| Clip thử | HOG đếm được mỗi khung | LBP đếm được mỗi khung | Thời gian xử lý 36 khung |
| --- | ---: | ---: | ---: |
| [5199637](video%20test/5199637-uhd_3840_2160_25fps.mp4) | 7 | 7 | Khoảng 6,34 giây |
| [7506877](video%20test/7506877-uhd_3840_2160_25fps.mp4) | 3 | 2 | Khoảng 3,77 giây |

- **FPS gốc** cho biết video có bao nhiêu khung hình trong mỗi giây. **FPS xử lý** cho biết chương trình xử lý được bao nhiêu khung hình trong mỗi giây. **ms/frame** cho biết thời gian trung bình để xử lý một khung. Ví dụ, 20 FPS xử lý tương ứng khoảng 50 ms/frame.
- Cả hai phương pháp báo cùng số mặt trên mẫu thứ nhất. Ở mẫu thứ hai, HOG báo thêm một mặt so với LBP. Để tính độ chính xác, cần đánh dấu các mặt thật trên từng khung rồi kiểm tra cả mặt bị bỏ sót và vùng bị nhận nhầm.
- Bộ kiểm thử của dự án có **135 bài đạt và 15 bài được bỏ qua** trong lần chạy này. Các bài kiểm tra gồm mở nguồn, phát và tua video, đồng bộ hai phương pháp và xử lý khuôn mặt trong một số tình huống mẫu.

## 7. Kết luận và giới hạn

Khi trình bày kết quả, có thể chọn một khung mà hai phương pháp báo số mặt khác nhau và chỉ ra vị trí chênh lệch. Khán giả sẽ thấy cụ thể vùng nào được khoanh và vùng nào bị bỏ qua.

Khuôn mặt có thể bị bỏ sót nếu quá nhỏ, thiếu sáng, bị che nhiều hoặc quay quá xa. Tính năng làm mờ áp dụng cho các vùng mặt đã phát hiện. Tốc độ xử lý phụ thuộc vào máy và nội dung video. Để đánh giá trên nhiều tình huống hơn, có thể dùng thêm các clip với ánh sáng, góc quay và khoảng cách khác nhau, rồi đối chiếu với vị trí khuôn mặt đánh dấu bằng tay.

## Phụ lục chạy và kiểm thử

Chép thư mục dự án sang máy Windows 64-bit và nhấp đúp `run.bat`. Lần đầu cần Internet và quyền ghi vào thư mục dự án để trình thiết lập chuẩn bị Python 3.12 và các thư viện trong `requirements.txt`. Nếu mở chương trình gặp lỗi, chạy `./run.bat` trong PowerShell và xem `.logs/setup.log`.

<details>
<summary>Lệnh PowerShell và các tệp chính</summary>

```powershell
# Mở webcam bằng HOG
./run.bat --method hog --source 0

# So sánh hai phương pháp và xuất MP4 làm mờ vào thư mục kết quả trống
./run.bat --source "video test/5199637-uhd_3840_2160_25fps.mp4" --report-dir "reports/demo" --compare --blur

# Xem toàn bộ tùy chọn dòng lệnh
./run.bat --help

# Chạy bộ kiểm thử sau khi thiết lập
./.venv/Scripts/python.exe -m unittest discover -s tests -q
```

| Tệp | Vai trò |
| --- | --- |
| `main.py`, `studio.py` | Mở nguồn, chạy chế độ xem và hiển thị giao diện Face Studio. |
| `detectors.py`, `HOG/detector.py` | Gọi bộ dò OpenCV LBP và Dlib HOG. |
| `maskdetection.py`, `realtime.py` | Hỗ trợ vùng mắt, mặt bị che và theo dõi vị trí giữa các khung. |
| `video_analysis.py` | Phân tích và ghi MP4. Chế độ báo cáo dòng lệnh xuất thêm CSV và SQLite. |

</details>
