# OpenLLM Serving & Benchmark Constitution

## Core Principles

### I. Kiến trúc mô-đun (Modular Architecture)

Hệ thống PHẢI tách biệt rõ ràng các trách nhiệm cốt lõi thành những mô-đun độc lập: phục vụ suy luận (inference serving), cổng API (API gateway), đánh giá hiệu suất (benchmarking), giám sát (monitoring/observability) và quản lý cấu hình (configuration).

Logic nghiệp vụ PHẢI độc lập với các chi tiết cơ sở hạ tầng (như engine suy luận cụ thể, lớp truyền tải HTTP, hay nơi lưu trữ tệp kết quả) thông qua các giao diện hoặc adapter tường minh. Dự án KHÔNG ĐƯỢC tách microservice không cần thiết hoặc thiết kế trừu tượng quá mức (over-engineering).

**Lý do**: Kiến trúc mô-đun gọn gàng giúp thay đổi hoặc mở rộng từng thành phần mà không gây hiệu ứng dây chuyền, đồng thời giữ chi phí phát triển và vận hành ở mức thực tế cho một hệ thống LLMOps.

### II. Độ tin cậy (Reliability)

Tất cả các yêu cầu từ bên ngoài PHẢI được xác thực đầy đủ về cấu trúc, kiểu dữ liệu và giá trị trước khi chuyển đến tầng suy luận, đồng thời trả về phản hồi lỗi nhất quán và có cấu trúc.

Hệ thống PHẢI xử lý khéo léo tình trạng máy chủ suy luận không khả dụng (unavailable), quá tải hoặc hết thời gian chờ (timeout) bằng cơ chế giới hạn thời gian chờ tường minh và mã lỗi dự đoán được. Hệ thống PHẢI cung cấp các điểm cuối kiểm tra trạng thái sống (health/liveness check) và mức độ sẵn sàng (readiness check) phản ánh đúng tình trạng hoạt động thực tế của cả cổng API lẫn backend suy luận.

Mã nguồn KHÔNG ĐƯỢC bỏ qua bất kỳ ngoại lệ nào một cách im lặng; mọi ngoại lệ PHẢI được xử lý rõ ràng, ghi nhật ký kèm ngữ cảnh hoặc chuyển tiếp lên tầng xử lý thích hợp.

**Lý do**: Hạ tầng phục vụ LLM thường xuyên chịu tải tính toán lớn và rủi ro gián đoạn backend; xử lý lỗi minh bạch và kiểm tra sẵn sàng chính xác là nền tảng cho vận hành hướng sản xuất.

### III. Kỹ thuật hiệu suất (Performance Engineering)

Bộ công cụ đánh giá hiệu suất (benchmark) PHẢI đo lường và báo cáo đầy đủ các chỉ số cốt lõi: TTFT (Time to First Token — thời gian đến mã thông báo đầu tiên), độ trễ đầu cuối (end-to-end latency), độ trễ giữa các mã thông báo (inter-token latency / TPOT khi đo được ở chế độ streaming), thông lượng (throughput), số yêu cầu mỗi giây (requests per second — RPS) và tỷ lệ lỗi (error rate).

Quy trình đo PHẢI tách bạch rõ ràng giữa thời gian tải mô hình (model load time), giai đoạn khởi động/làm nóng (warm-up) và suy luận ở trạng thái ổn định (steady-state inference); dữ liệu tải mô hình và làm nóng KHÔNG ĐƯỢC gộp vào thống kê trạng thái ổn định.

Mọi kết quả benchmark PHẢI ghi nhận đầy đủ bối cảnh thực thi gồm: thông số phần cứng (CPU, GPU, VRAM, RAM), định danh và phiên bản mô hình, cấu hình máy chủ suy luận, đặc tả khối lượng công việc (workload) và mức độ đồng thời (concurrency).

**Lý do**: Chỉ số hiệu năng LLM chỉ có giá trị kỹ thuật khi được đo tách bạch khỏi hiệu ứng khởi động lạnh và gắn liền với cấu hình phần cứng, mô hình và tải kiểm thử cụ thể.

### IV. Khả năng tái tạo (Reproducibility)

Tất cả các thư viện phụ thuộc PHẢI được cố định phiên bản (pinned versions) và định danh chính xác của mô hình (bao gồm phiên bản, tag hoặc cấu hình lượng tử hóa nếu có) PHẢI được ghi lại rõ ràng.

Cấu hình benchmark PHẢI được quản lý phiên bản (version-controlled) trong repository thay vì phụ thuộc vào tham số dòng lệnh rời rạc không được lưu vết. Dự án PHẢI cung cấp cấu hình triển khai Docker và Docker Compose có thể tái tạo được trên các môi trường nhất quán.

Mỗi đợt chạy thử nghiệm PHẢI lưu trữ siêu dữ liệu thử nghiệm (experiment metadata) cùng với kết quả benchmark thô (raw benchmark results) để hỗ trợ đối chiếu, kiểm toán và phân tích lại.

**Lý do**: Sai khác nhỏ về phiên bản thư viện, trọng số mô hình hay tham số runtime có thể làm lệch kết quả hiệu năng; khả năng tái tạo bảo đảm tính trung thực khoa học và kỹ thuật.

### V. Kiểm thử (Testing)

Dự án PHẢI áp dụng kiểm thử đơn vị (unit tests) cho các thành phần riêng biệt và kiểm thử tích hợp (integration tests) cho tương tác giữa cổng API và công cụ suy luận.

Bộ kiểm thử PHẢI bao phủ cả kịch bản suy luận thành công và kịch bản thất bại (timeout, máy chủ suy luận không khả dụng, đầu vào không hợp lệ, phản hồi lỗi từ backend). Hành vi truyền dữ liệu liên tục (streaming behavior) PHẢI được kiểm thử đầy đủ, bao gồm luồng chunk/SSE và xử lý gián đoạn.

Các phép tính thống kê và chỉ số benchmark (TTFT, độ trễ đầu cuối, độ trễ giữa các token, thông lượng, RPS, tỷ lệ lỗi) PHẢI được kiểm thử xác thực độ chính xác bằng bộ dữ liệu kiểm thử xác định (deterministic fixtures).

**Lý do**: Cơ chế streaming và phép tính tổng hợp hiệu năng rất dễ phát sinh lỗi tinh vi; kiểm thử tự động đa tầng bảo vệ cả độ ổn định dịch vụ lẫn độ chính xác của số liệu benchmark.

### VI. Bảo mật (Security)

Mã nguồn, tệp cấu hình và tệp Docker KHÔNG ĐƯỢC mã hóa cứng khóa API, token hay bất kỳ bí mật nào. Tất cả cấu hình nhạy cảm và cấu hình theo môi trường PHẢI được nạp qua biến môi trường, đi kèm tệp `.env.example` được cập nhật đầy đủ và không chứa bí mật thật.

Mọi đầu vào từ người dùng — bao gồm kích thước đầu vào (prompt/payload size) và các tham số tạo văn bản (generation parameters như `max_tokens`, `temperature`, `top_p`) — PHẢI được xác thực với ngưỡng giới hạn rõ ràng.

Phản hồi API KHÔNG ĐƯỢC để lộ lỗi nội bộ (như stack trace, cấu trúc đường dẫn nội bộ) hoặc bí mật ra bên ngoài; thông tin chẩn đoán chi tiết chỉ được ghi vào nhật ký nội bộ.

**Lý do**: Cổng API suy luận dễ bị lạm dụng tài nguyên tính toán hoặc rò rỉ dữ liệu nhạy cảm; việc kiểm soát đầu vào và quản lý bí mật đúng chuẩn là yêu cầu tối thiểu ngay từ giai đoạn MVP.

### VII. Chất lượng mã (Code Quality)

Mã nguồn Python PHẢI sử dụng gợi ý kiểu dữ liệu (Python type hints) đầy đủ cho chữ ký hàm, mô hình dữ liệu và giao diện giữa các mô-đun, đồng thời tuân thủ tiêu chuẩn PEP 8.

Hệ thống PHẢI sử dụng ghi nhật ký có cấu trúc (structured logging) có chứa ngữ cảnh cần thiết (ví dụ mã yêu cầu, mô-đun, độ trễ, mã lỗi) thay vì in chuỗi tự do. Các hàm PHẢI được giữ nhỏ gọn, đơn nhiệm và dễ bảo trì.

Các quyết định kiến trúc quan trọng PHẢI được ghi chép lại trong tài liệu kiến trúc (ví dụ Architecture Decision Records — ADR) kèm bối cảnh, lý do lựa chọn và các đánh đổi.

**Lý do**: Quy chuẩn kiểu dữ liệu, định dạng mã, nhật ký có cấu trúc và tài liệu quyết định kiến trúc giúp mã nguồn dễ đọc, dễ gỡ lỗi và bền vững khi dự án phát triển.

### VIII. Kiểm soát phạm vi (Scope Control)

Dự án PHẢI ưu tiên xây dựng phiên bản sản phẩm tối thiểu khả thi (MVP) hoàn chỉnh, vận hành ổn định và đo lường được đầy đủ luồng từ phục vụ đến đánh giá hiệu năng.

Trong phiên bản phát hành đầu tiên, dự án KHÔNG ĐƯỢC đưa vào Kubernetes, hệ thống phục vụ phân tán (distributed serving), hệ thống xác thực/phân quyền phức tạp hoặc các cơ chế điều phối (orchestration) nặng nề trừ khi có lý do kỹ thuật xác đáng được tài liệu hóa và phê duyệt rõ ràng.

Dự án PHẢI ưu tiên các giải pháp đơn giản, trực diện nhưng thể hiện năng lực kỹ thuật LLMOps thực thụ thay vì chạy theo độ phức tạp hạ tầng không cần thiết.

**Lý do**: Giữ phạm vi tập trung giúp đảm bảo chất lượng triển khai thực tế của MVP và tránh phân tán nguồn lực vào các lớp điều phối chưa cần thiết.

### IX. Tài liệu (Documentation)

Dự án PHẢI cung cấp tài liệu rõ ràng, đầy đủ và dễ làm theo cho: thiết lập môi trường (setup), triển khai (deployment), cách sử dụng API (kèm ví dụ trực quan cho cả non-streaming và streaming), khắc phục sự cố (troubleshooting) và đánh giá hiệu năng (benchmarking).

Tài liệu PHẢI trình bày trung thực về các hạn chế hiện tại, giả định thiết kế và những vấn đề đã biết (known limitations and known issues) của hệ thống.

**Lý do**: Tài liệu minh bạch giúp người dùng và kỹ sư vận hành có thể triển khai lại hệ thống, tự chạy benchmark và đánh giá chính xác giới hạn của giải pháp.

## Technical & Operational Standards

- **Ngôn ngữ & Chuẩn mã**: Python với type hints đầy đủ, tuân thủ PEP 8, kiểm tra tự động qua linter/formatter và type checker; sử dụng structured logging thống nhất trên toàn bộ dịch vụ và công cụ benchmark.
- **Đóng gói & Môi trường**: Cố định toàn bộ phiên bản phụ thuộc; cung cấp Dockerfile và `docker-compose.yml` tái tạo được; cấu hình qua biến môi trường và duy trì `.env.example` đồng bộ.
- **Giao diện vận hành**: Cổng API PHẢI cung cấp kiểm tra sức khỏe (health/liveness) và sẵn sàng (readiness), áp dụng giới hạn timeout rõ ràng khi gọi máy chủ suy luận, xác thực chặt chẽ kích thước đầu vào và tham số sinh, không rò rỉ chi tiết lỗi nội bộ.
- **Hiện vật đánh giá hiệu năng**: Cấu hình benchmark PHẢI được quản lý phiên bản; mỗi lần chạy PHẢI xuất siêu dữ liệu thử nghiệm (phần cứng, mô hình, cấu hình máy chủ, workload, concurrency, phiên bản mã) cùng kết quả thô tách biệt khỏi giai đoạn tải mô hình và warm-up.
- **Ranh giới phạm vi MVP**: Giới hạn triển khai phát hành đầu tiên ở mô hình đơn nút (single-node) với Docker/Docker Compose; mọi mở rộng sang Kubernetes, distributed serving, xác thực phức tạp hoặc orchestration nâng cao đều bị coi là vượt phạm vi nếu chưa có biện minh kỹ thuật được phê duyệt.

## Development Workflow & Quality Gates

- **Cổng kiểm tra Hiến pháp (Constitution Check)**: Mọi đặc tả (`/speckit-specify`) và kế hoạch triển khai (`/speckit-plan`) PHẢI đối chiếu với toàn bộ 9 nguyên tắc cốt lõi trước khi bắt đầu viết mã; bất kỳ ngoại lệ nào về độ phức tạp hoặc phạm vi PHẢI được ghi nhận rõ trong mục biện minh độ phức tạp (Complexity Tracking).
- **Cổng kiểm thử & chất lượng mã**: Không thay đổi nào được coi là hoàn tất nếu chưa vượt qua kiểm thử đơn vị, kiểm thử tích hợp (bao gồm cả kịch bản thành công, thất bại và streaming), kiểm thử xác thực phép tính benchmark, cùng các bước kiểm tra kiểu dữ liệu và PEP 8.
- **Cổng tài liệu & quyết định kiến trúc**: Mọi thay đổi ảnh hưởng đến API, biến môi trường, quy trình triển khai Docker, cấu hình benchmark hoặc kiến trúc mô-đun PHẢI cập nhật đồng thời tài liệu hướng dẫn, `.env.example`, mục hạn chế/vấn đề đã biết (nếu có) và ghi chép quyết định kiến trúc liên quan.
- **Quy tắc dữ liệu thực nghiệm**: Báo cáo hiệu năng chỉ được công bố trong tài liệu dự án khi có kèm cấu hình benchmark được quản lý phiên bản, siêu dữ liệu môi trường đầy đủ và tệp kết quả thô có thể kiểm chứng.

## Governance

Hiến pháp này có hiệu lực cao nhất đối với mọi thực hành kỹ thuật, đặc tả, kế hoạch thiết kế, mã nguồn, bài kiểm thử và tài liệu của dự án **OpenLLM Serving & Benchmark**. Mọi bước triển khai trong tương lai PHẢI tuân thủ các nguyên tắc được quy định tại đây.

**Quy trình sửa đổi**: Mọi đề xuất sửa đổi Hiến pháp PHẢI mô tả rõ lý do thay đổi, phạm vi ảnh hưởng tới kiến trúc/đặc tả/công cụ hiện có và kế hoạch chuyển đổi (nếu có thay đổi phá vỡ tương thích). Thay đổi chỉ có hiệu lực sau khi được rà soát và phê duyệt rõ ràng trước khi hợp nhất.

**Chính sách đánh phiên bản (Semantic Versioning)**:
- `MAJOR`: Gỡ bỏ nguyên tắc, nới lỏng bắt buộc không tương thích ngược hoặc định nghĩa lại ranh giới quản trị cốt lõi.
- `MINOR`: Bổ sung nguyên tắc/mục mới hoặc mở rộng đáng kể các quy định kỹ thuật bắt buộc.
- `PATCH`: Làm rõ diễn đạt, sửa lỗi chính tả hoặc tinh chỉnh phi ngữ nghĩa không thay đổi yêu cầu tuân thủ.

**Rà soát tuân thủ**: Mọi kế hoạch kỹ thuật và đợt rà soát mã nguồn (code review) PHẢI xác minh sự tuân thủ Hiến pháp, đặc biệt là tính mô-đun, độ tin cậy, bảo mật, phạm vi MVP và độ tin cậy của benchmark.

**Version**: 1.0.0 | **Ratified**: 2026-12-14 | **Last Amended**: 2026-12-14
