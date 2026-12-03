# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt`.
- **Số ảnh test và số box theo từng lớp:** Bộ test có 30 ảnh, gồm 80 box `car`, 9 box `truck` và 11 box `pedestrian`, tổng cộng 100 box. Tập test được khóa bằng SHA256 để bảo đảm sử dụng nhất quán giữa các vòng đánh giá.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Tôi sử dụng `py tools/al.py init --seed 42` để chọn 20 ảnh từ pool theo seed cố định, giúp kết quả chọn có thể tái lập và hạn chế việc lựa chọn chủ quan. Tôi kiểm tra lại toàn bộ danh sách: 20 ID duy nhất, đều tồn tại trong `data/frames.csv` và `data/pool/images`, đồng thời không có hai ảnh cùng recording cách nhau dưới 3 giây. Danh sách được lưu tại `selections/round0.txt`.
- **Quy ước tôi tự thêm khi gán nhãn:** Tôi tuân theo guideline gán nhãn của bài lab, kiểm tra bounding box và lớp đối tượng, giữ nhãn đúng, chỉnh sửa box chưa chính xác, bổ sung đối tượng bị thiếu và xóa nhãn sai. Tôi không ghi nhận quy ước bổ sung riêng ngoài guideline.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.689 | 0.837 | 0.820 | 0.828 | 0.941 | 0.301 | 0.823 |
| round0 | 20 | 0.722 | 0.814 | 0.790 | 0.802 | 0.931 | 0.444 | 0.791 |
| round1 | 35 | 0.747 | 0.832 | 0.890 | 0.860 | 0.933 | 0.442 | 0.865 |
| round2 | 50 | 0.737 | 0.804 | 0.860 | 0.831 | 0.951 | 0.381 | 0.879 |

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng IoU 0.50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

Kết quả cho thấy round1 đạt mAP50 cao nhất là 0.747, tăng 0.058 so với baseline 0.689. Round2 đạt 0.737, vẫn cao hơn baseline 0.048. Tuy nhiên, các chỉ số không tăng liên tục qua từng vòng, cho thấy việc bổ sung dữ liệu chưa chắc làm mọi mặt hiệu năng đều cải thiện.

## 3. Từng vòng active learning

Tôi đã duyệt đầy đủ 15/15 ảnh được chọn ở cả round1 và round2.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15/15 | 37 / 25 / 0 / 8 / 3 | `d19_230.jpg` có uncertainty 0.9230 và `d19_086.jpg` có uncertainty 0.9183. Đây là các ảnh có điểm bất định cao trong danh sách được xếp hạng. |
| round2 | 15/15 | 37 / 6 / 0 / 1 / 2 | `d19_207.jpg` có uncertainty 0.8811 và `d19_012.jpg` có uncertainty 0.8416. Đây là những ảnh được pipeline ưu tiên để con người kiểm tra. |

Điểm uncertainty phản ánh mức độ không chắc chắn của model theo cách tính của pipeline. Chỉ dựa vào điểm số chưa thể xác định chính xác nguyên nhân thị giác khiến model phân vân; cần kết hợp xem ảnh và dự đoán.

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** Theo bảng kết quả của bài lab, baseline đạt mAP50 0.689. Round2 đạt 0.737, tăng 0.048. AP50 của car tăng từ 0.941 lên 0.951; truck tăng từ 0.301 lên 0.381; pedestrian tăng từ 0.823 lên 0.879. Round1 có mAP50 cao nhất là 0.747, vì vậy round2 không phải vòng có kết quả tổng thể tốt nhất.
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?** So với baseline, truck tăng 0.080 AP50, là lớp có mức tăng lớn nhất. Tuy nhiên, truck vẫn là lớp có AP50 thấp nhất ở round2 với 0.381. Car đạt AP50 cao nhất ở round2 với 0.951. Điều này cho thấy model vẫn gặp khó khăn khi phân biệt các loại phương tiện.
- **Lỗi theo ID ảnh:** Ở ảnh `d19_037.jpg`, ground truth có hai đối tượng car. Model dự đoán đúng một car nhỏ với confidence 0.9078, nhưng dự đoán vùng của chiếc car lớn thành truck với confidence 0.9377. Đây là ví dụ model nhầm lớp: đối tượng car lớn bị bỏ sót ở lớp car và xuất hiện dự đoán sai ở lớp truck. Một giả thuyết là hình dạng hoặc kích thước phương tiện khiến model nhầm lẫn giữa car và truck.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?** Round0 sử dụng seed 42 để chọn 20 ảnh ban đầu từ pool, giúp lựa chọn có thể tái lập. Sang round1 và round2, pipeline sử dụng điểm uncertainty do model tạo ra để xếp hạng và ưu tiên các ảnh cần con người rà soát. Như vậy, vòng 0 dựa trên seed cố định, còn các vòng sau dựa trên mức độ không chắc chắn của model.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?** Bộ test chỉ có 30 ảnh từ ba đoạn ghi nên chưa đủ đại diện cho mọi tình huống giao thông, điều kiện ánh sáng, góc nhìn và mật độ phương tiện. Những ảnh trong cùng đoạn ghi có thể có đặc điểm tương đồng. Vì vậy, kết quả chỉ phản ánh hiệu năng trên tập test đã cung cấp, chưa thể khẳng định model tổng quát tốt trên mọi bối cảnh thực tế.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?** Tôi dừng ở round2 sau khi hoàn thành hai vòng active learning với tổng cộng 50 ảnh train. Round2 đã hoàn thành huấn luyện, đánh giá và lưu kết quả. Nếu có thêm hai giờ, tôi sẽ thực hiện round3 nếu pipeline cho phép, rà soát các trường hợp nhầm car và truck, kiểm tra false positive và false negative, sau đó so sánh kết quả với các vòng trước để đánh giá khả năng cải thiện.