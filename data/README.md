# Dữ liệu – VN-SLU (GĐ0a, kiểm tra ngày 07/12/2026)

## Nguồn
- Paper: Tran et al., *VN-SLU: A Vietnamese Spoken Language Understanding Dataset*, Interspeech 2024, doi:10.21437/Interspeech.2024-1976
- Repo: https://github.com/tuyen-tran1/VN-SLU
- Drive chính thức: https://drive.google.com/drive/folders/1BDKK8vg-tByTY2EUWi6aYDjqG1NIFG8H
- **License: không ghi.** Nhóm đã soạn email hỏi tác giả. Trước khi có trả lời: chỉ dùng cho học tập và **không đưa dữ liệu lên GitHub**.

## Đã tải (chỉ file nhãn; KHÔNG tải `data.zip` audio 1,68 GB)
Thư mục `raw/vnslu/`, tải ngày 07/12/2026:

| File | Số câu | SHA-256 |
|---|---|---|
| train.jsonl | 13.501 | `5be44a8b85867ac5cbee7fd1b3dadfacb2da70d99b348a2060137fb3bd7576d9` |
| dev.jsonl | 1.419 | `0ca254e970cead1cba81e48c80882bd11f9e599982ed57296546edf8ad2097ea` |
| test.jsonl | 2.401 | `920b1a31acebe04668153a74ea43d19f02c01c45141f4971ffc2b8fd5292b36c` |
| **Tổng** | **17.321** | khớp với paper |

Chạy lại bước kiểm tra: `python -I -X utf8 scripts/gd0a_check_vnslu.py data/raw/vnslu` (chạy từ thư mục gốc của repo)

## Định dạng (1 dòng JSON / câu)
```json
{"id": "64831a87...", "sentence": "cái đèn tranh trong nhà giữ đồ trường sa có còn không ấy ...",
 "intent": "kiểm tra tình trạng thiết bị",
 "sentence_annotation": "cái [ device : đèn tranh ] trong [ living_space : nhà giữ đồ trường sa ] ...",
 "entities": [{"type": "device", "filler": "đèn tranh"}, {"type": "living_space", "filler": "nhà giữ đồ trường sa"}],
 "file": "64831a87....wav"}
```
- **Không có speaker ID**, giới tính, vùng miền hay metadata nào khác. `data.zip` chỉ là một thư mục phẳng `data/audio/<id>.wav`, cũng không chứa thông tin người nói. Có 17.322 file wav: thừa 1 file không có nhãn, còn mọi câu có nhãn đều có audio.
- Slot ở dạng span trong ngoặc, **không phải BIO** → cần tự chuyển sang BIO (GĐ2).

## Đối chiếu với paper
| | Paper (Table 2) | Bản phát hành |
|---|---|---|
| Train | 14.867 | 13.501 train + 1.419 dev = 14.920 |
| Test | 2.454 | 2.401 |

→ Bản phát hành **có thêm tập dev**. Có **53 câu** được chuyển từ test sang train/dev (14.920 − 14.867 = 2.454 − 2.401 = 53). Như vậy số liệu trong paper **gần như so được** với test bản phát hành (lệch 2,2% số câu), nhưng **không khớp tuyệt đối**. Khi so sánh phải ghi rõ điều này.

## Kiểm tra chất lượng (các vấn đề phát hiện được)
1. **Tên slot không nhất quán:** cùng một khái niệm nhưng viết nhiều kiểu: `time at` (1.049) / `time_at` (994) / `timeat` (82); `number_of_serving` / `number_of_servings`; `song_gerne` (sai chính tả); có 1 nhãn rác `tôi và participants`. Vì vậy con số "57 slot type" của paper có trùng lặp. **Chưa gộp**: phải xem từng intent ở GĐ1 trước, vì có thể mỗi miền cố ý dùng một tên riêng.
2. **37 câu nhãn bị lệch ký tự**, ví dụ: `tắt cái đ [ device : đèn hắt ] iúp chị cái`. Ngoài ra có 574 câu chỉ khác ở khoảng trắng quanh dấu câu, xử lý được khi tách token.
3. **Rò rỉ câu trùng:** chỉ 14 câu test trùng nguyên văn với train → không đáng kể.
4. **Mất cân bằng intent:** ở train, intent ít nhất có 51 câu, nhiều nhất 1.311 câu. Ở dev và test, intent ít nhất chỉ có 3 câu.
5. **Value shift:** đúng như paper mô tả:
   - 48,2% giá trị slot (khác nhau) trong test chưa xuất hiện ở train
   - 42,3% câu test có ít nhất 1 giá trị chưa gặp; ở dev con số này là 31,8%
   - Phần lớn giá trị chưa gặp thuộc slot thời gian và địa điểm (ví dụ `time_at` 121/189). `device` (10/136) và `living_space` (10/100) hầu như đã gặp hết.
6. **Speaker-disjoint: KHÔNG kiểm chứng được** từ dữ liệu phát hành. Mình đã thử dùng timestamp trong `id` (ObjectId) làm proxy, nhưng không kết luận được vì crowdsourcing có nhiều người ghi âm cùng lúc.
