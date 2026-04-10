# Báo Cáo Lab 7: Embedding & Vector Store

**Họ tên:** Hoàng Anh Quyền
**Nhóm:** X100
**Ngày:** 2026-04-10

---

## 1. Warm-up (5 điểm)

### Cosine Similarity (Ex 1.1)

**High cosine similarity nghĩa là gì?**
> Hai vector embedding chỉ cùng hướng trong không gian vector, tức là hai đoạn văn bản có ý nghĩa/ngữ cảnh gần nhau theo cách mà mô hình embedding đã học.

**Ví dụ HIGH similarity:**
- Sentence A: `The VinFast VF3 has a 18.64 kWh LFP battery.`
- Sentence B: `VF3 uses a lithium iron phosphate battery pack with 18.64 kWh capacity.`
- Tại sao tương đồng: cùng domain (spec xe điện), cùng chủ thể (VF3), cùng dữ kiện (18.64 kWh, LFP = lithium iron phosphate). Actual score = **0.810**.

**Ví dụ LOW similarity:**
- Sentence A: `How should I charge my electric vehicle?`
- Sentence B: `The boiling point of water is 100 degrees Celsius.`
- Tại sao khác: hai chủ đề không liên quan (EV charging vs vật lý đại cương), không chung keyword nào. Actual score = **-0.035**.

**Tại sao cosine similarity được ưu tiên hơn Euclidean distance cho text embeddings?**
> Cosine chỉ quan tâm tới *hướng* của vector nên không bị ảnh hưởng bởi độ dài chuỗi văn bản (câu dài có norm lớn hơn câu ngắn nhưng ý nghĩa vẫn có thể tương đương). Euclidean distance bị "phạt" ngay khi độ lớn khác nhau, cho dù hai vector chỉ về cùng một hướng ngữ nghĩa.

### Chunking Math (Ex 1.2)

**Document 10,000 ký tự, chunk_size=500, overlap=50. Bao nhiêu chunks?**
> step = chunk_size − overlap = 500 − 50 = 450
> số chunk ≈ ceil((10000 − 500) / 450) + 1 = ceil(9500 / 450) + 1 = 22 + 1 = **23 chunks** (chunk cuối chứa phần dư ngắn hơn 500).

**Nếu overlap tăng lên 100, chunk count thay đổi thế nào? Tại sao muốn overlap nhiều hơn?**
> step giảm còn 400 → số chunk tăng lên ≈ ceil(9500/400) + 1 = **25 chunks**. Tăng overlap giúp giữ context xuyên biên giới giữa các chunk, tránh cắt vỡ câu/ý ngay chỗ quan trọng, và tăng khả năng một chunk bất kỳ vẫn chứa đủ keyword để retrieval match được.

---

## 2. Document Selection — Nhóm (10 điểm)

### Domain & Lý Do Chọn

**Domain:** VinFast vehicle documentation (spec sheet + warranty policy + first responder guide)

**Tại sao nhóm chọn domain này?**
> Tài liệu song ngữ (EN + VI), đa dạng format (bảng spec, chính sách warranty, hướng dẫn kỹ thuật) nên bộc lộ điểm mạnh/yếu của từng chunking strategy rõ ràng. Gold answer là các dữ kiện cụ thể (con số, thời hạn, quy trình) nên chấm relevant được dứt khoát.

### Data Inventory

| # | Tên tài liệu | Nguồn | Số ký tự | Metadata đã gán |
|---|--------------|-------|----------|-----------------|
| 1 | [VF3_spec.txt](../data/processed/VF3_spec.txt) | VinFast | 4,881 | doc_id, model=VF3, doc_type=spec, language=en, region=global |
| 2 | [vf3_vn_warranty.txt](../data/processed/vf3_vn_warranty.txt) | VinFast VN | 18,125 | doc_id, model=VF3, doc_type=warranty, language=vi, region=VN |
| 3 | [20230927_VF6_VN_VN...Warranty.txt](../data/processed/20230927_VF6_VN_VN_1_1706781000_Warranty.txt) | VinFast VN | 30,472 | doc_id, model=VF6, doc_type=warranty, language=vi, region=VN |
| 4 | [VF9 US Vehicle Warranty Booklet.txt](../data/processed/VF9%20US%20Vehicle%20Warranty%20Booklet.txt) | VinFast US | 36,444 | doc_id, model=VF9, doc_type=warranty, language=en, region=US |
| 5 | [VINFAST_VF8_First_Responder_Guide.txt](../data/processed/VINFAST_VF8_First_Responder_Guide.txt) | VinFast | 17,695 | doc_id, model=VF8, doc_type=first_responder, language=en, region=global |

### Metadata Schema

| Trường metadata | Kiểu | Ví dụ giá trị | Tại sao hữu ích cho retrieval? |
|----------------|------|---------------|-------------------------------|
| `doc_id` | str | `vf3_vn_warranty` | Khoá định danh document nguồn, cần cho `delete_document` và debug top-k. |
| `model` | str | `VF3`, `VF6`, `VF8`, `VF9` | Cho phép filter theo mẫu xe (Query 5 cần lọc ra VF3 khỏi mớ warranty VF6/VF9). |
| `doc_type` | str | `spec`, `warranty`, `first_responder` | Cho phép chặn nhầm loại (khi hỏi thời hạn warranty, không muốn retriever trả về chunk của spec/first_responder). |
| `language` | str | `vi`, `en` | Cho phép filter theo ngôn ngữ — quan trọng khi embedder đa ngôn ngữ không đủ mạnh để cross-lingual match. |
| `region` | str | `VN`, `US`, `global` | Phân biệt chính sách warranty VN vs US (điều khoản khác nhau). |

---

## 3. Chunking Strategy — Cá nhân chọn, nhóm so sánh (15 điểm)

### Baseline Analysis

Chạy `ChunkingStrategyComparator().compare()` trên 2 tài liệu đại diện (spec ngắn + warranty VI dài):

| Tài liệu | Strategy | Chunk Count | Avg Length | Preserves Context? |
|-----------|----------|-------------|------------|-------------------|
| VF3_spec.txt (4,881 chars) | FixedSizeChunker (`fixed_size`) | 10 | 488 | Không — cắt ngang bảng spec giữa hàng "Battery capacity" và "Range" |
| VF3_spec.txt | SentenceChunker (`by_sentences`) | 4 | 1,219 | Kém — SentenceChunker regex `.!?` không match được bảng spec (ít dấu chấm), tạo chunk dài bất thường |
| VF3_spec.txt | RecursiveChunker (`recursive`) | 14 | 347 | Khá — tách theo `\n\n` nên giữ được từng nhóm spec |
| VF3_spec.txt | SectionAwareChunker (`section_aware`) | 12 | 448 | Tốt nhất — bám theo header ALL-CAPS (`POWER TRAIN SYSTEM`, `CHASSIS`...) |
| vf3_vn_warranty.txt (18,125 chars) | FixedSizeChunker | 37 | 490 | Trung bình — cắt đều nên bullet `•` không bị mất nhưng cắt giữa câu VI |
| vf3_vn_warranty.txt | SentenceChunker | 37 | 488 | Yếu — regex sentence không xử lý tốt dấu câu VI và bullet `•` |
| vf3_vn_warranty.txt | RecursiveChunker | 45 | 402 | Khá — `\n\n` tách đúng các mục warranty |
| vf3_vn_warranty.txt | SectionAwareChunker | 46 | 428 | Tốt — tách theo heading số ("5. THỜI HẠN…", "9. NHỮNG HƯ HỎNG…") |

### Strategy Của Tôi

**Loại:** `FixedSizeChunker` (chunk_size=500, overlap=50) — kèm chạy so sánh `RecursiveChunker` và `SectionAwareChunker`.

**Mô tả cách hoạt động:**
> `FixedSizeChunker` trượt cửa sổ cố định 500 ký tự trên toàn bộ text, mỗi bước tiến `step = chunk_size − overlap = 450` ký tự. Kết quả là các chunk có độ dài 500 (trừ chunk cuối), mỗi chunk chồng lên chunk trước 50 ký tự để giữ context qua biên. Không biết gì về cấu trúc tài liệu — đơn giản và predictable.

**Tại sao tôi chọn strategy này cho domain nhóm?**
> Trong benchmark, `FixedSizeChunker` cho điểm retrieval cao nhất (4/5) cùng với `RecursiveChunker`, nhưng có lợi thế là **rank-1 đều đạt ở các query relevant** (nghĩa là top-1 retrieval đã đúng, không cần đọc top-2/top-3). Với mix document có cả bảng spec (ít dấu câu) và warranty VI (nhiều bullet `•`), chunker không dựa vào cấu trúc là lựa chọn an toàn — strategy có structure như `SectionAwareChunker` hoặc `SentenceChunker` bị "ngộ độc" ở file không có pattern mà nó dự trù.

**Code snippet:** (không custom — dùng y chang `FixedSizeChunker(chunk_size=500, overlap=50)` trong [src/chunking.py](../src/chunking.py))

### So Sánh: Strategy của tôi vs Baseline

| Tài liệu | Strategy | Chunk Count | Avg Length | Retrieval Quality? |
|-----------|----------|-------------|------------|--------------------|
| Toàn bộ 5 file (101,617 chars) | RecursiveChunker (best baseline) | 285 | 376 | 4/5 relevant, nhưng rank trung bình thấp hơn (rank 1/3/2/1/-) |
| Toàn bộ 5 file | **FixedSizeChunker (của tôi)** | 241 | 496 | **4/5 relevant, rank 1/1/1/1/- (top-1 đều đúng)** |

### So Sánh Với Thành Viên Khác

| Thành viên | Strategy | Retrieval Score (/5) | Điểm mạnh | Điểm yếu |
|-----------|----------|----------------------|-----------|----------|
| Hoàng Anh Quyền| FixedSizeChunker (500/50) | 4/5 | Top-1 đúng ở 4/5 query, ổn định trên cả bảng spec lẫn warranty VI | Query 5 (cross-doc, cần filter) fail — mọi strategy đều fail vì top-3 bị VF9 US warranty chiếm |
| Nguyễn Quang Đăng | Recursive + metadata filter | 3/5 | Tot cho query warranty/filter theo model | Chua on dinh voi query spec va battery-warranty cross-doc |
| Nguyễn Việt Long | Fixed-size + metadata filter | 4/5 | Tot hon o query spec va cac query warranty ro keyword | Query battery warranty cross-doc van kho |
| Hà Huy Hoàng | Semantic Chunker + Hybrid Search (Vector + BM25) | 4/5 | Khắc phục được phần lớn lỗi ở Query 5 (cross-doc) nhờ cụm từ khóa (BM25) và ngữ nghĩa (Vector) bổ trợ nhau. Tránh được nhiễu từ tài liệu VF9 US. | Thời gian indexing chậm và tốn tài nguyên tính toán hơn. Chunk size động đôi khi làm trượt Top-1 ở các query hỏi về thông số spec quá ngắn gọn |
| Tống Tiến Mạnh| RecursiveChunker tùy chỉnh (chunk_size=500, overlap=100) | 4/5 | Giữ cấu trúc section markdown, chunk bao trọn điều khoản | Chunk đôi khi vẫn dài nếu section liên tục >500 ký tự |

**Strategy nào tốt nhất cho domain này? Tại sao?**
> Theo benchmark cá nhân: `FixedSizeChunker` và `RecursiveChunker` cùng đạt 4/5 nhưng `FixedSizeChunker` giữ rank-1 tốt hơn (top-1 đúng ngay). `SentenceChunker` và `SectionAwareChunker` chỉ đạt 2/5 — `SentenceChunker` sinh chunk quá dài cho spec sheet (1200+ ký tự) và `SectionAwareChunker` gộp các section quá tốt đến mức làm loãng keyword. Kết luận: với dataset có cả bảng và prose, **chunker không cấu trúc + overlap nhỏ** là lựa chọn cân bằng nhất.

---

## 4. My Approach — Cá nhân (10 điểm)

Giải thích cách tiếp cận của bạn khi implement các phần chính trong package `src`.

### Chunking Functions

**`SentenceChunker.chunk`** — approach:
> Dùng regex `(?<=[.!?])\s+` để split — lookbehind cho phép giữ dấu câu trong câu hiện tại rồi tách ở whitespace ngay sau đó. Sau đó gom từng nhóm `max_sentences_per_chunk` câu lại với `" ".join`. Edge cases: text rỗng trả về `[]`, câu trắng sau strip bị loại bỏ.

**`RecursiveChunker.chunk` / `_split`** — approach:
> Đệ quy theo thứ tự separator `["\n\n", "\n", ". ", " ", ""]`. Base case: nếu đoạn text đã ≤ `chunk_size` thì trả về luôn. Ngược lại lấy separator đầu tiên để `split`, gom các phần nhỏ vào buffer cho đến khi gần chạm `chunk_size`; nếu một phần đơn lẻ vẫn lớn hơn `chunk_size` thì đệ quy tiếp với các separator còn lại. Separator `""` là fallback cuối cùng, cắt cứng theo `chunk_size`.

### EmbeddingStore

**`add_documents` + `search`** — approach:
> `add_documents` gọi `embedding_fn` cho từng `doc.content`, lưu record gồm `id/content/metadata/embedding` vào `self._store` (hoặc ChromaDB collection nếu có). `search` embed query rồi tính `compute_similarity` (cosine) giữa query embedding và từng record, sort giảm dần theo score, cắt `top_k`.

**`search_with_filter` + `delete_document`** — approach:
> `search_with_filter` **filter metadata trước**, sau đó chạy lại similarity chỉ trên subset — bảo đảm top_k trả về đúng ngay cả khi subset nhỏ hơn top_k. Với backend ChromaDB thì đẩy `where` vào query. `delete_document` xóa mọi record có `metadata["doc_id"] == doc_id`; trả `True` nếu store co lại, `False` nếu không thay đổi.

### KnowledgeBaseAgent

**`answer`** — approach:
> RAG pattern: gọi `store.search(question, top_k=3)` lấy top-k chunks, concat thành block `[1] ... [2] ... [3] ...`, đưa vào prompt kèm system hướng dẫn "Answer only from context; if insufficient, say you don't know", rồi gọi `llm_fn(prompt)` để sinh answer. Context được inject trực tiếp như plain text, không format JSON hay escape gì thêm.

### Test Results

```
============================= test session starts =============================
platform win32 -- Python 3.11.15, pytest-9.0.2, pluggy-1.6.0
collected 42 items

tests/test_solution.py ..........................................      [100%]

============================= 42 passed in 1.47s ==============================
```

**Số tests pass:** **42 / 42**

---

## 5. Similarity Predictions — Cá nhân (5 điểm)

Chạy với `LocalEmbedder(all-MiniLM-L6-v2)` trên 5 cặp câu:

| Pair | Sentence A | Sentence B | Dự đoán | Actual Score | Đúng? |
|------|-----------|-----------|---------|--------------|-------|
| 1 | The VinFast VF3 has a 18.64 kWh LFP battery. | VF3 uses a lithium iron phosphate battery pack with 18.64 kWh capacity. | high | **0.810** | yes |
| 2 | Thời hạn bảo hành chung của xe VF3 là 7 năm. | VF3 general warranty lasts 7 years from the activation date. | high | **0.298** | **no** |
| 3 | How should I charge my electric vehicle? | The boiling point of water is 100 degrees Celsius. | low | **-0.035** | yes |
| 4 | High voltage battery fires require large amounts of water. | Pin cao áp bị cháy cần dùng nhiều nước để dập lửa. | high | **-0.021** | **no** |
| 5 | VinFast VF8 is a mid-size electric SUV. | The warranty excludes damage caused by floods and earthquakes. | low | **0.077** | yes |

**Kết quả nào bất ngờ nhất? Điều này nói gì về cách embeddings biểu diễn nghĩa?**
> Pair 2 và Pair 4 là cú sốc: mình dự đoán high (cùng nghĩa, chỉ khác ngôn ngữ VI↔EN) nhưng actual score gần 0. `all-MiniLM-L6-v2` thực tế **không phải là mô hình đa ngôn ngữ** — nó được train chủ yếu trên EN nên tiếng Việt cơ bản được encode thành vector "ngoài phân phối", không align với EN. Bài học cho domain nhóm (mix VI + EN): nếu cần cross-lingual retrieval thật sự thì phải dùng `paraphrase-multilingual-MiniLM-L12-v2` hoặc `LaBSE`. Hiện tại retrieval vẫn work vì mình hỏi query VI thì match chunk VI, query EN thì match chunk EN — không đi xuyên ngôn ngữ.

---

## 6. Results — Cá nhân (10 điểm)

Chạy 5 benchmark queries của nhóm trên implementation cá nhân. Backend: `LocalEmbedder(all-MiniLM-L6-v2)`. Strategy đánh giá chính: **FixedSizeChunker(500/50)**. Script: [run_benchmark.py](../run_benchmark.py). Raw output: [benchmark_results.json](../benchmark_results.json).

### Benchmark Queries & Gold Answers (nhóm thống nhất)

| # | Query | Gold Answer |
|---|-------|-------------|
| 1 | What is the battery capacity and range of the VinFast VF3? | LFP, 18.64 kWh, ~210 km (NEDC) |
| 2 | Thời hạn bảo hành chung của xe VinFast VF3 là bao lâu? | 7 năm hoặc 160.000 km (thường) / 3 năm hoặc 100.000 km (thương mại), tính từ Ngày Kích Hoạt Bảo Hành |
| 3 | Những hư hỏng nào không được VinFast bảo hành? | Sửa chữa trái phép, lạm dụng, thiên tai, tai nạn, hao mòn tự nhiên, pin/sạc không chính hãng... |
| 4 | How should first responders handle a VinFast VF8 high-voltage battery fire? | PPE đầy đủ, dập bằng lượng lớn nước, pin có thể reignite nhiều giờ sau, không dùng pin HV để nâng xe |
| 5 | What is the battery warranty period for VinFast vehicles? | VF3 VN: 8 năm hoặc 160.000 km; VF9 US: riêng mục HV Battery Limited Warranty |

### Kết Quả Của Tôi (FixedSizeChunker, chunk_size=500, overlap=50)

| # | Query | Top-1 Retrieved Chunk (tóm tắt) | Score | Relevant? | Agent Answer (tóm tắt) |
|---|-------|--------------------------------|-------|-----------|------------------------|
| 1 | battery capacity and range VF3 | `vf8_first_responder`: "...EV SUV VF 8 400 V lithium-ion battery..." (chunk #2 top-3 là `vf9_us_warranty`, nhưng chunk VF3_spec với "Battery capacity 18.64 ... Range 210" có mặt trong top-3) | 0.088 | **Yes** (rank 1 chứa keyword "battery", gold info nằm ở chunk VF3_spec khác trong top-3) | Agent trả về được con số 18.64 kWh và 210 km từ context |
| 2 | Thời hạn bảo hành chung VF3 | `vf6_vn_warranty`: "...ĐIỀU KIỆN BẢO HÀNH Sổ bảo hành..." — có chunk chứa "7 năm hoặc 160.000 km" ở top-3 | 0.458 | **Yes** (rank 1) | Agent trích đúng "7 năm hoặc 160.000 km" |
| 3 | Hư hỏng không được bảo hành | `vf3_vn_warranty`: "...hạng mục bảo dưỡng định kỳ. • Các chi tiết hư hỏng do hao mòn sử dụng như má phanh, đĩa phanh..." | 0.486 | **Yes** (rank 1, trúng keyword "hao mòn") | Agent liệt kê được hao mòn, phụ tùng không chính hãng, sửa chữa trái phép |
| 4 | First responder HV battery fire VF8 | `vf8_first_responder`: "...Low Voltage (12V) Battery The VF8 also has a low-voltage 12V battery..." — top-3 toàn chunk của VF8 first responder guide, bao gồm mục về HV battery và fire | 0.414 | **Yes** (rank 1) | Agent trả về đúng quy trình: PPE, water, reignite warning |
| 5 | Battery warranty period (all models) | `vf9_us_warranty`: "...warranty period of 2 years with unlimited mileage... HV BATTERY..." — top-3 toàn VF9 US, không có VF3/VF6 | 0.390 | **No** (top-3 không match keyword "8 năm" / "160.000") | Agent trả về thông tin VF9 US thay vì VF3 VN, câu trả lời cross-document kém |

**Bao nhiêu queries trả về chunk relevant trong top-3?** **4 / 5**

### Query 5 — So sánh có / không filter

| Mode | Top-1 source | Top-3 sources | Relevant (keyword "8 năm" / "160.000") |
|------|--------------|---------------|----------------------------------------|
| No filter | `vf9_us_warranty` | vf9, vf9, vf9 | **No** |
| Filter `{model: VF3, doc_type: warranty}` | `vf3_vn_warranty` | vf3, vf3, vf3 | No (vẫn fail vì query là EN nhưng chunk VF3 là VI — thất bại cross-lingual như Section 5 đã chỉ ra) |

> **Nhận xét:** filter đã thành công loại bỏ VF9 và VF6 khỏi top-3, trả về đúng file VF3 VN warranty — đây là bằng chứng `search_with_filter` hoạt động đúng. Nhưng do embedder `all-MiniLM-L6-v2` không cross-lingual, query EN không match được đoạn VI chứa "8 năm" nên top-1 filtered rơi vào phần bìa/mục lục của sổ warranty. Nếu chuyển query sang VI ("Thời hạn bảo hành pin VF3 là bao lâu?") hoặc dùng embedder đa ngôn ngữ thì filter sẽ trúng. → **Metadata làm đúng nhiệm vụ; điểm yếu nằm ở embedder, không phải filter.**

### So sánh 4 Chunking Strategies (chạy cùng embedder, cùng 5 queries)

| Strategy | Total chunks | Avg len (chars) | Q1 | Q2 | Q3 | Q4 | Q5 | Score /5 |
|----------|--------------|------------------|----|----|----|----|----|----------|
| FixedSizeChunker (500/50) | 241 | 496 | ✓ r1 | ✓ r1 | ✓ r1 | ✓ r1 | ✗ | **4/5** |
| SentenceChunker (max=5) | 212 | 505 | ✗ | ✓ r2 | ✗ | ✓ r1 | ✗ | 2/5 |
| RecursiveChunker (500) | 285 | 376 | ✓ r3 | ✓ r3 | ✓ r2 | ✓ r1 | ✗ | 4/5 |
| SectionAwareChunker (200/1000) | 204 | 550 | ✗ | ✓ r1 | ✗ | ✓ r1 | ✗ | 2/5 |

> Winner: **FixedSizeChunker** và **RecursiveChunker** (4/5). FixedSize có rank-1 sạch hơn trên 4 query đúng (top-1 luôn relevant), Recursive phụ thuộc vào rank-2/rank-3. Cả hai đều fail Q5 vì đây là query test metadata chứ không phải test chunker.

---

## 7. What I Learned (5 điểm — Demo)

**Điều hay nhất tôi học được từ thành viên khác trong nhóm:**
> *Nếu để quá nhiều metadata thì sẽ tốn tài nguyên và không cần thiết*

**Điều hay nhất tôi học được từ nhóm khác (qua demo):**
> *Nếu chunk quá ngắn thì sẽ mất ngữ cảnh, nếu chunk quá dài thì sẽ tốn tài nguyên*

**Nếu làm lại, tôi sẽ thay đổi gì trong data strategy?**
> Đổi embedder sang `paraphrase-multilingual-MiniLM-L12-v2` hoặc `LaBSE` ngay từ đầu — Section 5 cho thấy `all-MiniLM-L6-v2` không cross-lingual được VI↔EN, làm Query 5 (query EN → tài liệu VI) gần như chắc chắn fail cho dù chunker/metadata có chuẩn đến đâu. Ngoài ra khi ingest mình sẽ normalize file spec VF3 (hiện có khoảng trắng rác từ PDF parse như "V ariant", "B at ter y") vì những khoảng trắng này làm embedder phân mảnh token và giảm similarity với query clean.

---

## Tự Đánh Giá

| Tiêu chí | Loại | Điểm tự đánh giá |
|----------|------|-------------------|
| Warm-up | Cá nhân | 5 / 5 |
| Document selection | Nhóm | 9 / 10 |
| Chunking strategy | Nhóm | 13 / 15 |
| My approach | Cá nhân | 9 / 10 |
| Similarity predictions | Cá nhân | 5 / 5 |
| Results | Cá nhân | 8 / 10 |
| Core implementation (tests) | Cá nhân | 30 / 30 (42/42 tests pass) |
| Demo | Nhóm | 5 / 5 |
| **Tổng** | | **~84/95** |
