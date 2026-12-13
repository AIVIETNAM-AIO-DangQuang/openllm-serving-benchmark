# Feature Specification: OpenLLM Serving & Benchmark

**Feature Branch**: `001-openllm-serving-benchmark`

**Created**: 2026-12-14

**Status**: Draft

**Input**: User description: "Xây dựng OpenLLM Serving & Benchmark – một nền tảng suy luận (inference) LLM tự vận hành, được thiết kế như một dự án thực hành LLMOps hướng tới môi trường thực tế (production). Bao gồm triển khai LLM mã nguồn mở, API tạo văn bản thông thường và streaming, giám sát trạng thái hệ thống (health, readiness, metrics), kiểm tra tải đồng thời (concurrent load tests), so sánh kết quả benchmark với 9 chỉ số chuẩn hóa, và triển khai toàn bộ hệ thống tái tạo được qua Docker Compose."

## Product Goal & Target Audience

**Mục tiêu sản phẩm**: Cho phép nhà phát triển và kỹ sư triển khai một mô hình ngôn ngữ lớn (LLM) mã nguồn mở tự vận hành trên máy trạm cục bộ có GPU hoặc máy chủ GPU, gửi yêu cầu suy luận qua API HTTP ở cả chế độ thông thường (non-streaming) và chế độ truyền phát từng phần (streaming), đồng thời đo lường và so sánh hiệu năng phục vụ dưới các mức tải đồng thời khác nhau. Trọng tâm của sản phẩm là thể hiện năng lực LLMOps và kỹ thuật suy luận thực tế (kiến trúc mô-đun, độ tin cậy, quan sát được, đo kiểm có thể tái tạo), không xây dựng một nền tảng AI thương mại toàn diện.

**Đối tượng người dùng**:
1. **Nhà phát triển ứng dụng (Developers)**: Cần tích hợp một LLM tự vận hành thông qua API HTTP nhất quán, rõ ràng và ổn định.
2. **Kỹ sư hiệu năng / LLMOps (Engineers)**: Cần đo kiểm, định lượng và so sánh hiệu năng suy luận LLM dưới nhiều mức độ đồng thời và cấu hình phục vụ.
3. **Người đánh giá kỹ thuật & nhà tuyển dụng (Technical Reviewers)**: Cần thẩm định kiến trúc hệ thống, cơ chế xử lý lỗi, khả năng tái tạo triển khai và tính chặt chẽ của phương pháp luận benchmark.

## Clarifications

### Session 2026-12-14

- Q: API suy luận của hệ thống nên sử dụng lược đồ yêu cầu/phản hồi tùy chỉnh gọn nhẹ hay tương thích với chuẩn OpenAI cho các điểm cuối tạo văn bản? → A: Sử dụng lược đồ REST tùy chỉnh gọn nhẹ (prompt-based với cấu trúc phản hồi và phong bì lỗi chuẩn hóa riêng, không triển khai lớp tương thích OpenAI trong MVP, kèm các điểm cuối vận hành `/model`, `/health`, `/ready`, `/metrics`).
- Q: Khi triển khai mô hình LLM trong bản MVP, hệ thống nên áp dụng chính sách thực thi phần cứng GPU và dự phòng CPU như thế nào? → A: Chỉ hỗ trợ GPU (GPU-only, fail-fast); yêu cầu bắt buộc có GPU tương thích cho dịch vụ suy luận và không dự phòng sang CPU — nếu không phát hiện GPU tương thích thì dịch vụ suy luận báo lỗi khởi động rõ ràng và từ chối sẵn sàng.
- Q: API truyền phát (streaming) nên sử dụng giao thức và định dạng sự kiện nào để phân tách từng phần token, tín hiệu kết thúc luồng và lỗi phát sinh giữa luồng? → A: Sử dụng Server-Sent Events (`text/event-stream`) với ba loại sự kiện có định danh rõ ràng mang payload JSON có cấu trúc: `event: token` (nội dung tăng dần; sự kiện `token` đầu tiên không rỗng đánh dấu mốc TTFT), `event: done` (lý do kết thúc và thống kê token), và `event: error` (phong bì lỗi chuẩn hóa an toàn trước khi đóng kết nối khi xảy ra lỗi giữa luồng).
- Q: Công cụ đánh giá hiệu năng (benchmark runner) trong bản MVP nên sử dụng mô hình phát tải vòng kín (closed-loop) hay vòng hở (open-loop)? → A: Chỉ sử dụng mô hình phát tải vòng kín (closed-loop) với số luồng đồng thời cố định `C` trong MVP (mỗi luồng gửi yêu cầu kế tiếp sau khi yêu cầu trước hoàn tất hoặc timeout cho đến đủ tổng số yêu cầu steady-state); báo cáo benchmark PHẢI công bố rõ giả định vòng kín và hạn chế coordinated omission so với tải vòng hở.
- Q: Siêu dữ liệu phần cứng, mô hình và cấu hình máy chủ cho mỗi đợt benchmark nên được thu thập theo cơ chế nào và xuất ra những định dạng tệp cấu trúc nào trong MVP? → A: Thu thập tự động kết hợp ghi đè tùy chọn (runner truy vấn `/model` để lấy siêu dữ liệu mô hình và cấu hình phục vụ không nhạy cảm, tự đọc thông số phần cứng GPU/CPU/RAM cục bộ khi khả dụng và cho phép ghi đè qua cấu hình benchmark khi chạy từ xa); xuất dữ liệu thô từng yêu cầu và bảng tổng hợp ở định dạng JSON, đồng thời xuất báo cáo so sánh ở định dạng Markdown và CSV.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Triển khai và kiểm tra trạng thái sẵn sàng của LLM mã nguồn mở (Priority: P1)

Người vận hành cấu hình định danh mô hình mã nguồn mở mong muốn và khởi chạy hệ thống phục vụ suy luận. Trong quá trình khởi động, hệ thống tải mô hình đã cấu hình, phản ánh chính xác trạng thái chưa sẵn sàng khi đang tải, chuyển sang sẵn sàng khi mô hình có thể phục vụ suy luận, cung cấp thông tin siêu dữ liệu về mô hình đang chạy, và báo cáo lỗi cụ thể, dễ chẩn đoán nếu quá trình tải mô hình thất bại.

**Why this priority**: Đây là năng lực nền tảng bắt buộc; mọi tính năng tạo văn bản, truyền phát và benchmark đều phụ thuộc vào việc mô hình được nạp thành công và báo hiệu sẵn sàng chính xác.

**Independent Test**: Có thể kiểm thử độc lập bằng cách khởi chạy hệ thống với một cấu hình mô hình hợp lệ và một cấu hình mô hình lỗi (ví dụ tên mô hình không tồn tại hoặc vượt quá bộ nhớ), sau đó truy vấn điểm cuối thông tin mô hình và kiểm tra trạng thái sẵn sàng trong và sau quá trình tải.

**Acceptance Scenarios**:

1. **Given** người vận hành đã cấu hình một định danh mô hình mã nguồn mở hợp lệ trong cấu hình môi trường, **When** người vận hành khởi chạy hệ thống, **Then** dịch vụ suy luận tự động tải mô hình đã cấu hình và ghi nhật ký thời điểm bắt đầu, trạng thái tiến trình và thời gian hoàn tất tải mô hình.
2. **Given** mô hình đang trong quá trình tải và chưa thể xử lý suy luận, **When** người vận hành hoặc client kiểm tra trạng thái sẵn sàng, **Then** hệ thống trả về trạng thái chưa sẵn sàng (HTTP `503`) kèm lý do rõ ràng cho thấy mô hình đang khởi tạo.
3. **Given** mô hình đã hoàn tất quá trình tải và sẵn sàng phục vụ, **When** người vận hành kiểm tra trạng thái sẵn sàng và gọi điểm cuối thông tin mô hình, **Then** kiểm tra sẵn sàng trả về trạng thái sẵn sàng (HTTP `200`) và điểm cuối thông tin mô hình trả về ít nhất: định danh mô hình, phiên bản/tag (nếu có), giới hạn ngữ cảnh/tham số hỗ trợ và trạng thái hoạt động hiện tại.
4. **Given** cấu hình chỉ định một mô hình không hợp lệ, thiếu quyền truy cập tệp trọng số, không phát hiện GPU tương thích hoặc không đủ tài nguyên VRAM/RAM, **When** hệ thống cố gắng khởi động và tải mô hình, **Then** dịch vụ suy luận không tự động chuyển sang CPU và không âm thầm bỏ qua lỗi mà dừng theo cơ chế fail-fast kèm thông báo lỗi chẩn đoán cụ thể (nguyên nhân, tên mô hình, trạng thái GPU, gợi ý khắc phục) vào nhật ký và giữ trạng thái sẵn sàng ở mức không sẵn sàng (HTTP `503`) mà không làm rò rỉ dữ liệu bí mật hay stack trace thô ra API công khai.

---

### User Story 2 - Thực hiện tạo văn bản đồng bộ qua API HTTP (Priority: P1)

Nhà phát triển (client) gửi một câu lệnh gợi ý (prompt) kèm các tham số tạo văn bản được hỗ trợ tới điểm cuối tạo văn bản qua HTTP và nhận về văn bản hoàn chỉnh cùng thống kê sử dụng token (nếu có). Khi yêu cầu không hợp lệ hoặc dịch vụ suy luận gặp sự cố/quá thời gian chờ, client nhận được mã lỗi HTTP chính xác và thông điệp lỗi có cấu trúc.

**Why this priority**: Tạo văn bản đồng bộ là luồng tương tác lõi cơ bản nhất cho mọi ứng dụng tiêu thụ LLM qua API.

**Independent Test**: Có thể kiểm thử độc lập bằng cách gửi các yêu cầu HTTP hợp lệ, yêu cầu sai định dạng/vượt ngưỡng tham số, và yêu cầu trong điều kiện dịch vụ suy luận bị ngắt hoặc phản hồi chậm vượt timeout để xác minh phản hồi và mã trạng thái HTTP.

**Acceptance Scenarios**:

1. **Given** hệ thống và mô hình đang ở trạng thái sẵn sàng, **When** client gửi một yêu cầu tạo văn bản hợp lệ chứa prompt và các tham số được hỗ trợ (như `max_tokens`, `temperature`, `top_p`, chuỗi dừng), **Then** API trả về HTTP `200` với nội dung văn bản được tạo, lý do kết thúc (ví dụ hoàn tất tự nhiên hoặc chạm giới hạn token), định danh mô hình đã phục vụ và thông tin sử dụng token (prompt tokens, completion tokens, total tokens nếu backend cung cấp; nếu không có phải ghi rõ trường giá trị null/không khả dụng).
2. **Given** client gửi yêu cầu thiếu prompt, prompt rỗng, vượt quá kích thước prompt tối đa cho phép, hoặc tham số tạo văn bản nằm ngoài miền hợp lệ (ví dụ `temperature` âm, `max_tokens` <= 0 hoặc vượt giới hạn tối đa, `top_p` ngoài `(0, 1]`), **When** API tiếp nhận yêu cầu, **Then** API từ chối ngay tại tầng xác thực với HTTP `400` hoặc `422` cùng thông điệp lỗi có cấu trúc nêu rõ trường dữ liệu vi phạm, và không chuyển tiếp yêu cầu sang dịch vụ suy luận.
3. **Given** dịch vụ suy luận thượng nguồn (upstream) đang tắt, mất kết nối hoặc chưa sẵn sàng, **When** client gửi yêu cầu tạo văn bản hợp lệ, **Then** API xử lý lỗi khéo léo và trả về HTTP `502` hoặc `503` với thông điệp lỗi có cấu trúc an toàn (không lộ stack trace hoặc chi tiết hạ tầng nhạy cảm), đồng thời ghi nhật ký chi tiết lỗi nội bộ.
4. **Given** dịch vụ suy luận xử lý vượt quá ngưỡng thời gian chờ (timeout) đã cấu hình, **When** hết thời gian chờ, **Then** API hủy chờ thượng nguồn, trả về HTTP `504` với mã lỗi timeout rõ ràng và ghi nhận sự kiện timeout trong nhật ký và chỉ số vận hành.

---

### User Story 3 - Truyền phát (Stream) các token được tạo (Priority: P1)

Nhà phát triển yêu cầu tạo văn bản ở chế độ truyền phát liên tục (streaming) để nhận nội dung ngay khi mô hình sinh ra từng phần, giúp giảm độ trễ cảm nhận và cho phép đo lường TTFT và ITL. Client phân biệt rõ từng phần nội dung với tín hiệu kết thúc, hệ thống giải phóng tài nguyên sạch sẽ khi client ngắt kết nối sớm, và xử lý minh bạch lỗi phát sinh giữa luồng.

**Why this priority**: Truyền phát token là năng lực thiết yếu của hệ thống phục vụ LLM hướng sản xuất và là điều kiện bắt buộc để đo chính xác TTFT và ITL trong đánh giá hiệu năng.

**Independent Test**: Có thể kiểm thử độc lập bằng cách gửi yêu cầu streaming và quan sát các phần tử (chunks) đến tuần tự trước khi hoàn tất, kiểm tra sự kiện kết thúc luồng, chủ động ngắt kết nối client giữa chừng để xác minh tài nguyên thượng nguồn được hủy bỏ, và mô phỏng lỗi thượng nguồn giữa luồng để kiểm tra phản hồi lỗi.

**Acceptance Scenarios**:

1. **Given** hệ thống đang ở trạng thái sẵn sàng, **When** client gửi yêu cầu tạo văn bản với chế độ streaming được bật, **Then** API trả về phản hồi Server-Sent Events (`text/event-stream`) gửi các sự kiện `event: token` (payload JSON chứa nội dung tăng dần) ngay khi mô hình sinh ra thay vì đệm toàn bộ văn bản đến cuối.
2. **Given** một luồng tạo văn bản đang diễn ra bình thường, **When** quá trình sinh kết thúc, **Then** máy chủ gửi sự kiện kết thúc tường minh `event: done` (payload JSON chứa lý do kết thúc, `request_id` và thống kê token nếu có) tách biệt hoàn toàn với các sự kiện `event: token`, rồi đóng luồng sạch sẽ.
3. **Given** client đang nhận luồng token nhưng chủ động đóng kết nối trước khi mô hình sinh xong, **When** API phát hiện kết nối client bị ngắt, **Then** API dừng đọc và hủy yêu cầu tương ứng ở dịch vụ suy luận thượng nguồn trong vòng thời gian hợp lý, ghi nhận sự kiện hủy trong nhật ký và không để lại tác vụ nền hay kết nối mở dư thừa.
4. **Given** lỗi thượng nguồn hoặc hết thời gian chờ xảy ra sau khi phản hồi streaming đã bắt đầu gửi các phần đầu tiên, **When** lỗi phát sinh giữa luồng, **Then** API gửi sự kiện lỗi tường minh `event: error` chứa phong bì lỗi JSON chuẩn hóa (không chứa stack trace hay bí mật), đóng luồng có kiểm soát và tăng bộ đếm lỗi/timeout trong chỉ số vận hành.
5. **Given** yêu cầu streaming có tham số đầu vào không hợp lệ, **When** API tiếp nhận yêu cầu, **Then** API từ chối trước khi mở luồng bằng mã lỗi HTTP `400` hoặc `422` tương tự chế độ không truyền phát.

---

### User Story 7 - Triển khai toàn bộ hệ thống tái tạo được qua Docker Compose (Priority: P1)

Người vận hành có thể khởi chạy, cấu hình và dừng toàn bộ hệ thống — bao gồm dịch vụ cổng API và dịch vụ suy luận giao tiếp qua mạng nội bộ Docker — chỉ bằng cấu hình Docker Compose và tệp biến môi trường, kèm tài liệu hướng dẫn vận hành và khắc phục sự cố rõ ràng.

**Why this priority**: Khả năng triển khai tái tạo trong một lệnh trên môi trường container hóa là yếu tố cốt lõi để dự án thực sự vận hành được, kiểm thử được và đánh giá được bởi bất kỳ kỹ sư nào (đúng Hiến pháp mục IV và VIII).

**Independent Test**: Có thể kiểm thử độc lập trên một máy sạch có sẵn Docker và Docker Compose bằng cách sao chép `.env.example`, khởi động stack, xác minh hai dịch vụ giao tiếp thành công qua mạng nội bộ, gửi yêu cầu tạo văn bản, sau đó dừng và dọn dẹp hệ thống theo đúng tài liệu hướng dẫn.

**Acceptance Scenarios**:

1. **Given** người vận hành sao chép tệp mẫu cấu hình môi trường (`.env.example`) và điền các biến cần thiết (định danh mô hình, cổng dịch vụ, giới hạn timeout, tham số suy luận), **When** chạy lệnh khởi động Docker Compose, **Then** cả dịch vụ API và dịch vụ suy luận được khởi tạo thành công mà không cần chỉnh sửa thủ công mã nguồn hay Dockerfile.
2. **Given** cả hai dịch vụ đang chạy trong Docker Compose, **When** dịch vụ API gửi yêu cầu đến dịch vụ suy luận, **Then** giao tiếp diễn ra qua mạng nội bộ Docker (internal network) bằng tên dịch vụ cấu hình, và dịch vụ suy luận không bắt buộc phải phơi bày công khai ra ngoài nếu người vận hành không yêu cầu.
3. **Given** toàn bộ hệ thống đang hoạt động, **When** người vận hành chạy lệnh dừng hệ thống theo tài liệu, **Then** các container tắt khéo léo (graceful shutdown) mà không để lại tiến trình treo hoặc tài nguyên mạng hỏng.
4. **Given** một người dùng mới lần đầu triển khai dự án, **When** làm theo tài liệu hướng dẫn thiết lập, khởi động, tắt hệ thống và khắc phục sự cố (ví dụ thiếu VRAM/RAM, cổng bị chiếm, tải mô hình chậm), **Then** họ có thể dựng và xác minh hệ thống hoạt động thành công mà không cần kiến thức ngầm về mã nguồn.

---

### User Story 4 - Giám sát trạng thái sức khỏe, độ sẵn sàng và chỉ số vận hành (Priority: P2)

Client, công cụ giám sát hoặc người vận hành có thể kiểm tra riêng biệt trạng thái sống của API (liveness/health), trạng thái sẵn sàng phục vụ của mô hình (readiness), và thu thập các chỉ số vận hành (operational metrics) phản ánh lưu lượng, lỗi, timeout và độ trễ của hệ thống.

**Why this priority**: Trong môi trường sản xuất, cần phân biệt rạch ròi giữa "cổng API vẫn đang chạy" và "mô hình suy luận sẵn sàng nhận tải", đồng thời có dữ liệu vận hành theo thời gian thực để theo dõi sức khỏe dịch vụ.

**Independent Test**: Có thể kiểm thử độc lập bằng cách gọi các điểm cuối health, readiness và metrics trong 3 trạng thái: (a) API chạy nhưng backend suy luận đang tắt/đang tải, (b) cả hai sẵn sàng, và (c) sau khi gửi một số yêu cầu thành công và lỗi.

**Acceptance Scenarios**:

1. **Given** dịch vụ cổng API đang chạy nhưng dịch vụ suy luận chưa khởi động xong hoặc tạm thời không khả dụng, **When** client gọi điểm cuối health (liveness) và điểm cuối readiness, **Then** điểm cuối health trả về HTTP `200` (xác nhận tiến trình API khả dụng) trong khi điểm cuối readiness trả về HTTP `503` kèm thông tin rõ ràng rằng backend suy luận/mô hình chưa sẵn sàng.
2. **Given** cả dịch vụ API và mô hình suy luận đều hoạt động bình thường, **When** client gọi điểm cuối health và readiness, **Then** cả hai đều trả về HTTP `200`, và phản hồi readiness nêu rõ trạng thái kiểm tra phụ thuộc thượng nguồn.
3. **Given** hệ thống đã xử lý một tập các yêu cầu suy luận thành công, lỗi và quá thời gian chờ, **When** người vận hành truy vấn điểm cuối chỉ số vận hành (operational metrics), **Then** hệ thống cung cấp các số liệu tích lũy chính xác bao gồm ít nhất: tổng số yêu cầu (phân tách thành công/lỗi/timeout), số yêu cầu đang xử lý đồng thời (in-flight), thống kê độ trễ yêu cầu và lượng token đã xử lý (nếu có).
4. **Given** điểm cuối kiểm tra sức khỏe hoặc chỉ số vận hành được gọi thường xuyên, **When** kiểm tra nội dung phản hồi, **Then** phản hồi không bao giờ chứa khóa API, biến môi trường nhạy cảm hay nội dung prompt của người dùng.

---

### User Story 5 - Chạy các bài kiểm tra tải đồng thời (Priority: P2)

Người vận hành cấu hình và thực thi công cụ đánh giá hiệu năng (benchmark runner) với các tham số tùy chỉnh về mức độ đồng thời (concurrency), số lượng yêu cầu, giai đoạn làm nóng (warm-up), tập câu lệnh gợi ý (prompts), độ dài đầu ra và chế độ streaming/non-streaming. Công cụ đo lường đầy đủ các chỉ số độ trễ, thông lượng, ghi nhận mọi yêu cầu thành công/thất bại/timeout và xuất kết quả ra tệp dữ liệu có cấu trúc kèm siêu dữ liệu thử nghiệm.

**Why this priority**: Đo kiểm hiệu năng đồng thời là nửa giá trị cốt lõi còn lại của nền tảng **OpenLLM Serving & Benchmark**, trực tiếp phục vụ kỹ sư đánh giá năng lực suy luận dưới tải thực tế.

**Independent Test**: Có thể kiểm thử độc lập bằng cách chạy công cụ benchmark với một tệp cấu hình có quản lý phiên bản (ví dụ 2 mức concurrency nhỏ, kèm warm-up và steady-state) hướng tới hệ thống đang chạy, rồi kiểm tra tệp kết quả thô và tệp tổng hợp xuất ra có đầy đủ các chỉ số, siêu dữ liệu và khớp với công thức tính toán.

**Acceptance Scenarios**:

1. **Given** hệ thống phục vụ LLM đang sẵn sàng và người vận hành cung cấp một tệp cấu hình benchmark hợp lệ (quy định mức độ đồng thời cố định `C`, số yêu cầu warm-up, số yêu cầu steady-state, nguồn prompt, `max_tokens`, timeout và chế độ streaming), **When** người vận hành thực thi bài kiểm tra tải, **Then** công cụ chạy xong toàn bộ giai đoạn warm-up trước, sau đó phát tải theo mô hình vòng kín (closed-loop) duy trì tối đa `C` yêu cầu đồng thời (mỗi luồng chỉ gửi yêu cầu tiếp theo khi yêu cầu trước hoàn tất hoặc timeout) cho đến khi hết tổng số yêu cầu steady-state.
2. **Given** một đợt chạy benchmark đã hoàn tất, **When** kiểm tra dữ liệu xuất ra, **Then** hệ thống tạo ra tệp kết quả có cấu trúc gồm: (a) siêu dữ liệu thử nghiệm (thời điểm chạy, thông số phần cứng, mô hình, cấu hình phục vụ, cấu hình tải), (b) kết quả thô từng yêu cầu (thành công/lỗi/timeout, thời gian bắt đầu, TTFT nếu streaming, độ trễ toàn trình, số token đầu vào/đầu ra, mã lỗi), và (c) bản tổng hợp đầy đủ 9 chỉ số hiệu năng chuẩn hóa chỉ tính trên giai đoạn steady-state.
3. **Given** trong quá trình chạy tải cao có một phần yêu cầu bị lỗi HTTP hoặc vượt timeout, **When** đợt chạy hoàn tất, **Then** công cụ benchmark không bị dừng đột ngột (crash), vẫn ghi nhận chính xác số lượng và nguyên nhân từng yêu cầu lỗi/timeout, tính đúng tỷ lệ lỗi và tỷ lệ timeout, và loại trừ các yêu cầu thất bại khỏi phân phối độ trễ thành công.
4. **Given** cấu hình benchmark có tham số không hợp lệ (ví dụ concurrency <= 0, số yêu cầu steady-state <= 0, tập prompt trống hoặc đường dẫn API không hợp lệ), **When** người vận hành khởi chạy benchmark, **Then** công cụ từ chối ngay từ đầu với thông báo lỗi rõ ràng mà không tạo tệp kết quả rác.

---

### User Story 6 - So sánh kết quả đánh giá hiệu năng và lập báo cáo minh bạch (Priority: P3)

Người vận hành tổng hợp và so sánh kết quả từ nhiều lần chạy benchmark khác nhau — chẳng hạn giữa các mức độ đồng thời khác nhau (ví dụ concurrency 1, 4, 8, 16) hoặc giữa các cấu hình phục vụ khác nhau (ví dụ giới hạn độ dài đầu ra, tham số batching/mô hình) — để tạo ra báo cáo so sánh có cấu trúc nêu rõ siêu dữ liệu phần cứng/mô hình, tách bạch warm-up và steady-state, đồng thời trình bày phương pháp luận và các hạn chế của phép đo.

**Why this priority**: So sánh có kiểm soát giữa các cấu hình và mức tải giúp biến dữ liệu đo thô thành nhận định kỹ thuật có giá trị cho quyết định vận hành LLMOps; câu chuyện này xây dựng trực tiếp trên kết quả xuất ra từ US5.

**Independent Test**: Có thể kiểm thử độc lập bằng cách cung cấp hai hoặc nhiều tệp kết quả benchmark từ các lần chạy khác nhau (hoặc bộ dữ liệu thử nghiệm xác định) cho công cụ tổng hợp/so sánh, rồi kiểm tra báo cáo đầu ra có đối chiếu chính xác các chỉ số, gắn siêu dữ liệu và cảnh báo khi các lần chạy khác nhau về phần cứng hoặc mô hình.

**Acceptance Scenarios**:

1. **Given** người vận hành có nhiều tệp kết quả benchmark chạy trên cùng cấu hình mô hình/phần cứng với các mức độ đồng thời khác nhau, **When** chạy tính năng so sánh benchmark, **Then** hệ thống tạo báo cáo đối chiếu cạnh nhau toàn bộ các chỉ số chính (TTFT, End-to-End P50/P90/P95/P99, ITL, Output tokens/s, Aggregate throughput, RPS thành công, tỷ lệ lỗi, tỷ lệ timeout) theo từng mức đồng thời.
2. **Given** người vận hành so sánh hai kết quả từ các cấu hình phục vụ khác nhau (ví dụ hai bộ tham số cấu hình máy chủ suy luận hoặc hai mô hình), **When** báo cáo được tạo, **Then** báo cáo hiển thị rõ bảng chênh lệch cấu hình phục vụ, thông tin mô hình và thông số phần cứng của từng lần chạy, đồng thời cảnh báo tường minh nếu phần cứng hoặc workload giữa các lần chạy không đồng nhất.
3. **Given** các lần chạy đầu vào đều bao gồm giai đoạn warm-up và steady-state, **When** tạo báo cáo so sánh, **Then** báo cáo phân tách rõ thời gian tải mô hình (nếu có), thông tin warm-up và các chỉ số steady-state, đảm bảo dữ liệu warm-up không bị pha trộn vào bảng so sánh hiệu năng ổn định.
4. **Given** bất kỳ báo cáo benchmark nào được xuất ra, **When** kỹ sư hoặc nhà đánh giá đọc báo cáo, **Then** báo cáo luôn bao gồm phần mô tả phương pháp luận đo (mô hình phát tải vòng kín, định nghĩa công thức chính, cách tính phân vị R-7, chế độ streaming/non-streaming) và mục các hạn chế/yếu tố ảnh hưởng (bao gồm hạn chế coordinated omission của tải vòng kín so với tải vòng hở, tải mạng nội bộ, ước lượng/thiếu token nếu backend không trả về, môi trường đơn nút).

---

### Edge Cases & Failure Scenarios

- **Prompt rỗng, toàn khoảng trắng hoặc vượt ngưỡng kích thước**: Yêu cầu PHẢI bị từ chối ngay tại tầng xác thực với mã lỗi `400`/`422` trước khi chạm tới dịch vụ suy luận.
- **Tham số sinh mâu thuẫn hoặc biên**: Ví dụ `max_tokens = 0`, `max_tokens` vượt quá ngữ cảnh tối đa của mô hình, `temperature < 0`, `top_p = 0` hoặc `top_p > 1`, danh sách chuỗi dừng vượt quá giới hạn — tất cả PHẢI bị chặn kèm thông báo chi tiết từng trường sai.
- **Yêu cầu gửi đến khi mô hình đang tải (cold start)**: API đang sống (health = `200`), readiness = `503`, và yêu cầu tạo văn bản trả về `503` (Service Unavailable) có thông điệp rõ ràng thay vì treo vô thời hạn.
- **Máy chủ suy luận gặp sự cố đột ngột (OOM/crash) giữa lúc phục vụ nhiều yêu cầu đồng thời**: Các yêu cầu đang chờ nhận được phản hồi lỗi `502`/`503` (hoặc sự kiện lỗi nếu đang streaming), readiness tự động chuyển sang không sẵn sàng, và cổng API vẫn duy trì hoạt động không bị sập theo.
- **Client ngắt kết nối sớm trong chế độ streaming**: Kết nối tới dịch vụ suy luận thượng nguồn PHẢI được hủy bỏ để tránh tiêu tốn tài nguyên GPU sinh token vô ích (no orphaned generation tasks).
- **Phản hồi sinh ra 0 token hoặc đúng 1 token**:
  - Với 0 token: TTFT và ITL PHẢI được đánh dấu `N/A` (không chia cho 0), độ trễ toàn trình vẫn được ghi nhận nếu yêu cầu kết thúc hợp lệ.
  - Với đúng 1 token ($O_i = 1$): TTFT hợp lệ (khi streaming), còn ITL PHẢI được đánh dấu `N/A` (vì mẫu số $O_i - 1 = 0$).
- **Backend suy luận không trả về thông tin đếm token (`prompt_tokens` / `completion_tokens`)**: Hệ thống PHẢI phản ánh tường minh sự thiếu hụt đó (trả `null`/`N/A`) trong API và báo cáo benchmark thay vì âm thầm thay bằng `0` làm sai lệch throughput.
- **Toàn bộ yêu cầu trong đợt chạy benchmark đều thất bại hoặc timeout ($N_{\text{ok}} = 0$)**: Công cụ benchmark vẫn xuất báo cáo hợp lệ với `Error Rate = 100%`, các phân vị độ trễ và throughput đánh dấu `N/A` (không bị lỗi chia cho 0 hoặc trả về `0 ms`).
- **Tải đồng thời có yêu cầu vượt quá tổng timeout nhưng backend phản hồi trễ**: Client/runner hủy sau đúng ngưỡng timeout cấu hình và phân loại yêu cầu vào nhóm timeout (đồng thời tính vào tổng lỗi).
- **Thiếu hoặc không tương thích GPU khi khởi động dịch vụ suy luận**: Hệ thống PHẢI thất bại sớm (fail-fast) với thông báo lỗi rõ ràng về yêu cầu GPU, KHÔNG tự động dự phòng sang CPU; cổng API (nếu chạy độc lập) phản ánh `/ready = 503` cho đến khi có dịch vụ suy luận GPU khỏe mạnh.
- **Cấu hình môi trường thiếu biến bắt buộc hoặc sai định dạng khi khởi động**: Dịch vụ PHẢI dừng khởi động ngay (fail-fast) kèm thông báo rõ biến môi trường nào thiếu/sai thay vì chạy với trạng thái không nhất quán.
- **Rò rỉ thông tin nhạy cảm khi xảy ra lỗi**: Khi dịch vụ thượng nguồn trả về thông điệp chứa chi tiết nội bộ, khóa hoặc stack trace, cổng API PHẢI làm sạch thông điệp trả về cho client và chỉ ghi chi tiết chẩn đoán vào nhật ký nội bộ.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001 (API tạo văn bản đồng bộ)**: Hệ thống PHẢI cung cấp một điểm cuối HTTP theo lược đồ REST tùy chỉnh gọn nhẹ (prompt-based, không yêu cầu tương thích chuẩn OpenAI trong MVP) chấp nhận `prompt` và các tham số tạo văn bản được hỗ trợ (bao gồm ít nhất `max_tokens`, `temperature`, `top_p` và `stop`), trả về phản hồi JSON có cấu trúc gồm văn bản được tạo, lý do kết thúc, định danh mô hình, mã yêu cầu (`request_id`) và thống kê sử dụng token (nếu khả dụng).
- **FR-002 (API tạo văn bản truyền phát - Streaming)**: Hệ thống PHẢI cung cấp cơ chế tạo văn bản truyền phát bằng giao thức Server-Sent Events (`text/event-stream`) với ba loại sự kiện có định danh rõ ràng mang payload JSON: `event: token` cho từng phần nội dung tăng dần, `event: done` cho tín hiệu kết thúc kèm lý do kết thúc và thống kê token (nếu có), và `event: error` cho phong bì lỗi chuẩn hóa an toàn nếu có sự cố giữa luồng; đồng thời hủy tác vụ thượng nguồn khi client ngắt kết nối sớm.
- **FR-003 (Thông tin mô hình & cấu hình phục vụ)**: Hệ thống PHẢI cung cấp điểm cuối HTTP riêng (`/model`) trả về siêu dữ liệu của mô hình đang phục vụ và ảnh chụp cấu hình phục vụ không nhạy cảm phục vụ tái tạo benchmark, tối thiểu gồm: định danh mô hình, phiên bản/tag (nếu có), trạng thái sẵn sàng, thời gian tải mô hình, các tham số cấu hình phục vụ không chứa bí mật (như giới hạn ngữ cảnh/đầu ra, cấu hình lượng tử hóa nếu có) và thông tin thiết bị GPU đang sử dụng (nếu backend cung cấp).
- **FR-004 (Kiểm tra trạng thái hoạt động & độ sẵn sàng)**: Hệ thống PHẢI cung cấp hai điểm cuối tách biệt cho kiểm tra trạng thái sống của cổng API (`/health`) và trạng thái sẵn sàng của mô hình/dịch vụ suy luận (`/ready`), trong đó `/ready` PHẢI kiểm tra thực tế khả năng sẵn sàng của dịch vụ suy luận và trả về `503` khi mô hình chưa sẵn sàng ngay cả khi `/health` vẫn trả về `200`.
- **FR-005 (Chỉ số vận hành - Operational Metrics)**: Hệ thống PHẢI cung cấp điểm cuối chỉ số vận hành riêng (`/metrics`) theo dõi số yêu cầu (tổng, thành công, lỗi theo loại, timeout), số yêu cầu đang xử lý đồng thời, độ trễ và lưu lượng token (nếu có).
- **FR-006 (Xác thực đầu vào nghiêm ngặt)**: Hệ thống PHẢI xác thực toàn bộ yêu cầu từ bên ngoài trước khi chuyển tới dịch vụ suy luận, bao gồm: kiểm tra kiểu dữ liệu, kích thước prompt tối thiểu/tối đa, và giới hạn hợp lệ của mọi tham số tạo văn bản; trả về mã lỗi HTTP `400`/`422` kèm mô tả lỗi có cấu trúc khi vi phạm.
- **FR-007 (Xử lý lỗi & quá thời gian chờ thượng nguồn)**: Cổng API PHẢI áp dụng giới hạn timeout cấu hình được cho mọi cuộc gọi đến dịch vụ suy luận, phân biệt rõ lỗi quá thời gian chờ (`504`) với lỗi dịch vụ thượng nguồn không khả dụng/lỗi nội bộ (`502`/`503`), không bỏ qua bất kỳ ngoại lệ nào một cách im lặng và không làm rò rỉ stack trace hoặc bí mật ra phản hồi client.
- **FR-008 (Công cụ chạy đánh giá hiệu năng - Benchmark Runner)**: Hệ thống PHẢI cung cấp công cụ thực thi benchmark đọc cấu hình được quản lý phiên bản, vận hành theo mô hình phát tải vòng kín (closed-loop) với mức độ đồng thời cố định `C` tùy chỉnh được, hỗ trợ cấu hình số lượng yêu cầu warm-up (chạy hoàn tất trước khi mở cửa sổ đo), số lượng yêu cầu steady-state, tập prompt, giới hạn độ dài nội dung sinh, timeout và chế độ streaming/non-streaming.
- **FR-009 (Thu thập siêu dữ liệu & xuất kết quả benchmark dạng JSON)**: Công cụ benchmark PHẢI thu thập tự động siêu dữ liệu mô hình và cấu hình phục vụ không nhạy cảm từ điểm cuối `/model`, tự đọc thông số phần cứng cục bộ (GPU, VRAM, CPU, RAM, hệ điều hành) khi khả dụng và cho phép ghi đè tường minh qua tệp cấu hình benchmark (ví dụ khi benchmark từ máy khách từ xa), sau đó xuất đồng thời dưới định dạng **JSON**: (a) siêu dữ liệu thử nghiệm (thời điểm chạy, mã phiên bản mã nguồn/git commit nếu có, phần cứng, mô hình, cấu hình máy chủ, cấu hình kịch bản benchmark và mức đồng thời `C`), (b) bản ghi thô từng yêu cầu (phân tách warm-up và steady-state), và (c) bản tổng hợp đầy đủ 9 chỉ số hiệu năng chuẩn hóa.
- **FR-010 (So sánh & báo cáo benchmark dạng Markdown và CSV)**: Hệ thống PHẢI cung cấp khả năng tổng hợp và so sánh nhiều tệp kết quả benchmark JSON (theo mức độ đồng thời hoặc theo cấu hình phục vụ) và xuất báo cáo so sánh ở cả hai định dạng **Markdown** (dễ đọc, đính kèm trực tiếp vào tài liệu/Git) và **CSV** (dạng bảng phục vụ phân tích/vẽ biểu đồ), tách biệt rõ warm-up với steady-state, hiển thị siêu dữ liệu phần cứng/mô hình, cảnh báo khác biệt bối cảnh và đính kèm mục phương pháp luận cùng hạn chế phép đo.
- **FR-011 (Triển khai tái tạo bằng Docker Compose)**: Dự án PHẢI cung cấp cấu hình triển khai bằng Docker và Docker Compose chạy đồng thời dịch vụ cổng API và dịch vụ suy luận giao tiếp qua mạng nội bộ Docker, cấu hình qua biến môi trường kèm tệp `.env.example`, và đi kèm hướng dẫn đầy đủ về thiết lập, khởi động, tắt hệ thống, sử dụng API, benchmark và khắc phục sự cố.
- **FR-012 (Báo cáo lỗi khởi động & tải mô hình rõ ràng)**: Dịch vụ suy luận PHẢI yêu cầu GPU tương thích (không dự phòng sang CPU); khi quá trình khởi động hoặc nạp mô hình thất bại (không có GPU tương thích, sai tên mô hình, thiếu tệp, thiếu VRAM/tài nguyên, cấu hình không hợp lệ), hệ thống PHẢI dừng fail-fast kèm thông báo lỗi chẩn đoán cụ thể vào nhật ký vận hành và phản ánh trạng thái chưa sẵn sàng qua điểm cuối `/ready`.

### Non-Functional Requirements

- **NFR-001 (Độ tin cậy dưới tải đồng thời)**: Hệ thống PHẢI duy trì tính ổn định khi phục vụ đồng thời nhiều yêu cầu mà không xảy ra rò rỉ bộ nhớ/kết nối hay sập cổng API khi dịch vụ suy luận chậm hoặc gián đoạn.
- **NFR-002 (Xử lý lỗi rõ ràng & nhất quán)**: Mọi phản hồi lỗi HTTP và lỗi truyền phát PHẢI tuân theo một cấu trúc thống nhất (mã lỗi, thông điệp an toàn, mã định danh yêu cầu để đối chiếu nhật ký).
- **NFR-003 (Khả năng tái tạo của triển khai và benchmark)**: Các thư viện phụ thuộc PHẢI được cố định phiên bản, cấu hình triển khai và cấu hình benchmark PHẢI được quản lý phiên bản trong repository để có thể tái lập kết quả trên cùng phần cứng và mô hình.
- **NFR-004 (Kiến trúc mô-đun dễ bảo trì)**: Hệ thống PHẢI tách biệt rõ các mô-đun phục vụ suy luận, cổng API, đánh giá hiệu năng, giám sát và quản lý cấu hình, giữ logic nghiệp vụ độc lập với chi tiết hạ tầng.
- **NFR-005 (Khả năng cấu hình linh hoạt)**: Định danh mô hình, tham số phục vụ, ngưỡng giới hạn đầu vào, thời gian chờ và cấu hình benchmark PHẢI tùy chỉnh được thông qua biến môi trường hoặc tệp cấu hình mà không cần sửa mã nguồn.
- **NFR-006 (Quản lý bí mật an toàn)**: Tuyệt đối KHÔNG mã hóa cứng khóa API, token hay bí mật trong mã nguồn, cấu hình benchmark hoặc tệp Docker; mọi biến nhạy cảm PHẢI được nạp qua biến môi trường và không xuất hiện trong nhật ký hay phản hồi API.
- **NFR-007 (Nhật ký vận hành có cấu trúc)**: Toàn bộ dịch vụ PHẢI ghi nhật ký có cấu trúc gắn ngữ cảnh (dấu thời gian, mức độ, mã yêu cầu, tên thành phần, độ trễ, mã trạng thái/lỗi) hỗ trợ truy vết sự cố nhanh chóng.
- **NFR-008 (Kiểm thử tự động toàn diện)**: Dự án PHẢI bao gồm kiểm thử đơn vị, kiểm thử tích hợp giữa cổng API và dịch vụ suy luận (bao phủ thành công, thất bại, timeout), kiểm thử hành vi streaming và kiểm thử xác thực độ chính xác của tất cả phép tính chỉ số benchmark.

### Benchmark Metrics & Calculation Definitions

Tất cả các chỉ số dưới đây PHẢI được tính **chỉ trên giai đoạn trạng thái ổn định (steady-state)** trong mô hình phát tải vòng kín (closed-loop) ở mức đồng thời cố định $C$, loại trừ hoàn toàn thời gian tải mô hình ($T_{\text{load}}$) và toàn bộ $N_{\text{warmup}}$ yêu cầu làm nóng.

**Ký hiệu chuẩn**:
- $N_{\text{total}}$: Tổng số yêu cầu được phát trong giai đoạn steady-state.
- $N_{\text{ok}}$: Số yêu cầu steady-state hoàn tất thành công với phản hồi hợp lệ.
- $N_{\text{err}} = N_{\text{total}} - N_{\text{ok}}$: Tổng số yêu cầu steady-state thất bại (bao gồm timeout, lỗi HTTP 4xx/5xx, lỗi kết nối, gián đoạn luồng hoặc phản hồi không hợp lệ).
- $N_{\text{timeout}}$: Số yêu cầu steady-state thất bại do vượt ngưỡng thời gian chờ cấu hình ($N_{\text{timeout}} \subseteq N_{\text{err}}$).
- $T_{\text{wall}}$ (giây): Tổng thời gian đồng hồ thực (wall-clock duration) của giai đoạn steady-state, tính từ thời điểm phát yêu cầu đầu tiên ($\min_i t_{\text{req}, i}$) đến thời điểm hoàn tất/kết thúc yêu cầu cuối cùng ($\max_i t_{\text{end}, i}$).
- Với mỗi yêu cầu thành công $i \in \{1, \dots, N_{\text{ok}}\}$:
  - $t_{\text{req}, i}$: Thời điểm benchmark runner bắt đầu gửi yêu cầu $i$.
  - $t_{\text{first}, i}$: Thời điểm benchmark runner nhận được sự kiện `event: token` đầu tiên có nội dung không rỗng của yêu cầu $i$ (chỉ đo ở chế độ streaming).
  - $t_{\text{end}, i}$: Thời điểm benchmark runner nhận hoàn tất phản hồi hoặc sự kiện `event: done` của yêu cầu $i$.
  - $I_i$: Số token đầu vào (prompt tokens) của yêu cầu $i$ (nếu được báo cáo).
  - $O_i$: Số token đầu ra (output/completion tokens) của yêu cầu $i$.

**Định nghĩa chi tiết 9 chỉ số bắt buộc**:

1. **Thời gian tạo token đầu tiên (Time To First Token — TTFT)** *(đơn vị: ms)*:
   - Công thức cho mỗi yêu cầu streaming thành công có $O_i \ge 1$:
     $$\text{TTFT}_i = (t_{\text{first}, i} - t_{\text{req}, i}) \times 1000$$
   - Báo cáo giá trị trung bình và các phân vị P50, P90, P95, P99 trên tập yêu cầu streaming thành công có $O_i \ge 1$.
   - Với chế độ không truyền phát (non-streaming) hoặc yêu cầu có $O_i = 0$, TTFT PHẢI được ghi nhận là `N/A` (không thay bằng độ trễ toàn trình).

2. **Độ trễ yêu cầu toàn trình (End-to-End Request Latency)** *(đơn vị: ms)*:
   - Công thức cho mỗi yêu cầu thành công $i$:
     $$L_i = (t_{\text{end}, i} - t_{\text{req}, i}) \times 1000$$
   - Báo cáo trung bình, tối thiểu, tối đa và các phân vị P50, P90, P95, P99 trên tập $N_{\text{ok}}$ yêu cầu thành công (không trộn các yêu cầu lỗi/timeout).

3. **Độ trễ giữa các token (Inter-Token Latency — ITL)** *(đơn vị: ms/token)*:
   - Công thức chuẩn cho mỗi yêu cầu streaming thành công có $O_i > 1$:
     $$\text{ITL}_i = \frac{(t_{\text{end}, i} - t_{\text{first}, i}) \times 1000}{O_i - 1}$$
   - Báo cáo trung bình và các phân vị P50, P90, P95, P99 trên tập yêu cầu streaming thành công có $O_i > 1$.
   - Với chế độ non-streaming hoặc khi $O_i \le 1$, ITL PHẢI được đánh dấu `N/A`. (Nếu các chunk chứa nhiều token, báo cáo PHẢI ghi chú rõ đây là ITL trung bình theo từng yêu cầu).

4. **Số lượng token đầu ra trên mỗi giây (Output Tokens per Second)** *(đơn vị: tokens/s)*:
   - **Cấp hệ thống (System output token throughput — chỉ số chính)**:
     $$\text{Output TPS}_{\text{system}} = \frac{\sum_{i=1}^{N_{\text{ok}}} O_i}{T_{\text{wall}}}$$
   - **Cấp từng yêu cầu (Per-request output rate — chỉ số bổ sung)**:
     - Trung bình toàn trình theo yêu cầu: $\frac{O_i}{t_{\text{end}, i} - t_{\text{req}, i}}$.
     - Tốc độ giải mã theo yêu cầu (khi streaming và $O_i > 1$): $\frac{O_i - 1}{t_{\text{end}, i} - t_{\text{first}, i}}$.
   - Nếu $T_{\text{wall}} \le 0$ hoặc số token đầu ra không khả dụng, đánh dấu `N/A`.

5. **Tổng lưu lượng xử lý (Aggregate Throughput)** *(đơn vị: tokens/s)*:
   - Công thức khi cả số token đầu vào $I_i$ và đầu ra $O_i$ đều khả dụng:
     $$\text{Aggregate Throughput} = \frac{\sum_{i=1}^{N_{\text{ok}}} (I_i + O_i)}{T_{\text{wall}}}$$
   - Nếu $I_i$ không được backend cung cấp, hệ thống PHẢI đánh dấu `N/A` cho Aggregate Throughput kết hợp (và ghi chú rõ lý do), KHÔNG được ngầm gán $I_i = 0$ gây nhầm lẫn với Output TPS.

6. **Số lượng yêu cầu trên mỗi giây (Requests per Second — RPS)** *(đơn vị: req/s)*:
   - **RPS thành công (Successful RPS — chỉ số chính)**:
     $$\text{RPS}_{\text{ok}} = \frac{N_{\text{ok}}}{T_{\text{wall}}}$$
   - **RPS gửi đi (Attempted RPS — chỉ số tham chiếu)**:
     $$\text{RPS}_{\text{attempted}} = \frac{N_{\text{total}}}{T_{\text{wall}}}$$
   - Cả hai chỉ số PHẢI được ghi nhãn rõ ràng để tránh hiểu nhầm lỗi nhanh là hiệu năng cao.

7. **Tỷ lệ lỗi (Error Rate)** *(đơn vị: %)*:
   - Công thức:
     $$\text{Error Rate} = \frac{N_{\text{err}}}{N_{\text{total}}} \times 100\%$$
   - Trong đó $N_{\text{err}}$ bao gồm tất cả các yêu cầu không thành công (kể cả timeout), kèm bảng phân rã theo loại lỗi (timeout, upstream unavailable, validation error, stream error).

8. **Tỷ lệ quá thời gian chờ (Timeout Rate)** *(đơn vị: %)*:
   - Công thức:
     $$\text{Timeout Rate} = \frac{N_{\text{timeout}}}{N_{\text{total}}} \times 100\%$$
   - Phản ánh phần trăm yêu cầu bị ngắt do vượt ngưỡng timeout cấu hình (tập con của $N_{\text{err}}$).

9. **Các phân vị độ trễ (Latency Percentiles: P50, P90, P95, P99)** *(đơn vị: ms)*:
   - Áp dụng thống nhất thuật toán **nội suy tuyến tính chuẩn (R-7 linear interpolation)**: với mảng $n$ giá trị hợp lệ đã sắp xếp tăng dần $x_0 \le x_1 \le \dots \le x_{n-1}$ và phân vị $p \in \{50, 90, 95, 99\}$:
     $$k = \frac{p}{100} \cdot (n - 1), \quad f = \lfloor k \rfloor, \quad c = \lceil k \rceil$$
     $$P_p = x_f + (k - f) \cdot (x_c - x_f)$$
   - Tính cho từng phân phối độ trễ có sẵn mẫu: End-to-End Latency, TTFT (streaming) và ITL (streaming với $O_i > 1$). Khi $n = 0$, tất cả phân vị PHẢI trả về `N/A`.

### Key Entities

- **Model Profile (Hồ sơ mô hình)**: Đại diện cho mô hình LLM mã nguồn mở đang được phục vụ (cung cấp qua `/model`); các thuộc tính chính gồm định danh mô hình, phiên bản/tag, cấu hình lượng tử hóa (nếu có), giới hạn độ dài ngữ cảnh/đầu ra, ảnh chụp cấu hình phục vụ không nhạy cảm, thông tin GPU, trạng thái nạp (loading/ready/failed) và thời gian tải mô hình.
- **Inference Request & Response (Yêu cầu & Phản hồi suy luận)**: Đại diện cho một lần gọi tạo văn bản; gồm mã yêu cầu (request ID), nội dung prompt, các tham số tạo văn bản (`max_tokens`, `temperature`, `top_p`, `stop`, cờ `stream`), nội dung văn bản sinh ra (toàn bộ hoặc từng chunk), lý do kết thúc, thống kê token và trạng thái/mã lỗi nếu thất bại.
- **Health & Readiness Status (Trạng thái sức khỏe & sẵn sàng)**: Đại diện cho tình trạng vận hành tại thời điểm kiểm tra; tách biệt trạng thái tiến trình cổng API với trạng thái kết nối và sẵn sàng của dịch vụ suy luận/mô hình, kèm dấu thời gian và chi tiết lỗi an toàn nếu chưa sẵn sàng.
- **Operational Metric Snapshot (Ảnh chụp chỉ số vận hành)**: Tập các bộ đếm và phân phối tích lũy của dịch vụ (số yêu cầu thành công/lỗi/timeout, yêu cầu đang xử lý, độ trễ, token đã xử lý).
- **Benchmark Configuration (Cấu hình đánh giá hiệu năng)**: Đặc tả được quản lý phiên bản cho một bài kiểm tra tải; gồm tên kịch bản, mức độ đồng thời, số yêu cầu warm-up, số yêu cầu steady-state, tập prompt/đặc tả workload, tham số tạo văn bản, chế độ streaming và giới hạn timeout.
- **Benchmark Run & Raw Record (Đợt chạy & Bản ghi thô benchmark)**: Đại diện cho kết quả một lần thực thi bài kiểm tra (xuất dưới định dạng JSON); gồm siêu dữ liệu thử nghiệm thu thập tự động kèm ghi đè tùy chọn (thời điểm, phiên bản mã nguồn, thông số phần cứng, hồ sơ mô hình, cấu hình máy chủ suy luận, cấu hình kịch bản benchmark), danh sách bản ghi thô từng yêu cầu (phân tách warm-up vs steady-state) và bản tổng hợp 9 chỉ số hiệu năng.
- **Comparison Report (Báo cáo so sánh hiệu năng)**: Kết quả đối chiếu từ hai hay nhiều Benchmark Run (xuất dưới định dạng Markdown và CSV); gồm bảng so sánh các chỉ số steady-state, siêu dữ liệu phần cứng/mô hình của từng lần chạy, cảnh báo sai khác bối cảnh, mô tả phương pháp luận (bao gồm giả định vòng kín) và danh sách hạn chế.

## Scope Boundaries (Out of Scope)

Các thành phần sau được **loại trừ rõ ràng** khỏi phiên bản sản phẩm tối thiểu khả thi (MVP) ban đầu:
- Điều phối container bằng **Kubernetes** (Helm charts, operators, autoscaling đa nút).
- **Suy luận phân tán trên nhiều nút** (Multi-node distributed inference).
- **Định tuyến giữa nhiều mô hình** (Multi-model routing hoặc quản lý nhiều mô hình chạy song song trong cùng một phiên bản phục vụ).
- **Xác thực người dùng, phân quyền phức tạp và thanh toán** (User authentication, RBAC, billing, quota theo tài khoản).
- **Tinh chỉnh mô hình** (Fine-tuning / LoRA training pipelines).
- **RAG** (Retrieval-Augmented Generation, vector databases, tài liệu hóa ngữ cảnh ngoài).
- **Bảng điều khiển giao diện người dùng web** (Web UI dashboard).
- **Quản lý đa người dùng / đa đối tượng thuê** (Multi-tenancy).

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001 (Khởi chạy tái tạo end-to-end)**: Một kỹ sư sử dụng môi trường có sẵn Docker và Docker Compose có thể làm theo tài liệu hướng dẫn, sao chép `.env.example` và đưa toàn bộ hệ thống (API + dịch vụ suy luận) lên trạng thái sẵn sàng phục vụ thành công ở lần thử đầu tiên mà không cần sửa mã nguồn, với thời gian thiết lập thao tác thủ công dưới 10 phút (không tính thời gian tải trọng số mô hình qua mạng).
- **SC-002 (Độ chính xác phân tách Health vs Readiness)**: 100% các bài kiểm tra trạng thái khi mô hình đang tải hoặc dịch vụ suy luận bị ngắt đều cho thấy điểm cuối health trả về thành công (`200`) đồng thời điểm cuối readiness trả về chưa sẵn sàng (`503`).
- **SC-003 (Độ bao phủ xử lý lỗi & xác thực)**: 100% các kịch bản yêu cầu đầu vào không hợp lệ, timeout và dịch vụ suy luận không khả dụng đều trả về đúng nhóm mã trạng thái HTTP quy định (`400`/`422`, `504`, `502`/`503`) với cấu trúc lỗi chuẩn hóa và 0 trường hợp rò rỉ stack trace hoặc giá trị bí mật ra phản hồi client.
- **SC-004 (Độ sạch tài nguyên khi streaming bị ngắt)**: Trong 100% kịch bản kiểm thử client ngắt kết nối sớm khi đang truyền phát, tác vụ suy luận phía thượng nguồn được hủy bỏ sạch sẽ và số yêu cầu đang xử lý đồng thời (in-flight) trở về `0` sau khi các luồng đã ngắt.
- **SC-005 (Hoàn tất kiểm tra tải đồng thời & xuất kết quả)**: Người vận hành có thể thực thi bài kiểm tra tải đồng thời với tối thiểu 3 mức độ đồng thời khác nhau (ví dụ concurrency 1, 4, 8) và thu được 100% tệp kết quả có cấu trúc chứa đầy đủ siêu dữ liệu thử nghiệm, dữ liệu thô từng yêu cầu và toàn bộ 9 chỉ số hiệu năng chuẩn hóa.
- **SC-006 (Độ chính xác tính toán chỉ số benchmark)**: 100% các phép tính của 9 chỉ số hiệu năng (bao gồm tách biệt warm-up khỏi steady-state, nội suy phân vị P50/P90/P95/P99, và xử lý `N/A` khi $O_i \le 1$ hoặc $N_{\text{ok}} = 0$) khớp chính xác với giá trị tham chiếu trong bộ dữ liệu kiểm thử tự động xác định (sai số làm tròn chấp nhận được nhỏ hơn $10^{-6}$).
- **SC-007 (Báo cáo so sánh minh bạch)**: Báo cáo so sánh tạo ra từ nhiều đợt chạy benchmark bao gồm đầy đủ bảng đối chiếu theo mức độ đồng thời hoặc cấu hình phục vụ, siêu dữ liệu phần cứng/mô hình, tách bạch warm-up và steady-state, phương pháp luận tính toán và danh sách các hạn chế đã biết.
- **SC-008 (Tính toàn vẹn phạm vi MVP & tài liệu)**: Hệ thống hoàn chỉnh không chứa bất kỳ thành phần nào thuộc danh mục Out of Scope, vượt qua toàn bộ bộ kiểm thử tự động (unit, integration, streaming, benchmark calculation), và tài liệu cho phép người đánh giá kỹ thuật hiểu rõ kiến trúc, tự chạy benchmark và nắm rõ các hạn chế của hệ thống.

## Assumptions

- **Mô hình đơn lẻ trên một nút có GPU (Single-node GPU-only, single-model)**: Mỗi phiên bản triển khai phục vụ đúng một mô hình LLM mã nguồn mở được chỉ định qua cấu hình môi trường trên một máy chủ đơn có GPU tương thích (không hỗ trợ suy luận dự phòng trên CPU trong MVP). Các bài kiểm thử đơn vị và kiểm thử tích hợp dùng mô phỏng backend vẫn có thể chạy tự động trên môi trường CI không có GPU.
- **Môi trường mạng tin cậy cho MVP**: Do xác thực người dùng nằm ngoài phạm vi MVP, hệ thống được giả định triển khai trong môi trường cục bộ hoặc mạng nội bộ tin cậy; tuy nhiên vẫn thực thi chặt chẽ việc quản lý biến môi trường, xác thực đầu vào và không rò rỉ lỗi nội bộ.
- **Ngưỡng giới hạn mặc định có thể cấu hình**: Các giới hạn mặc định hợp lý cho kích thước prompt tối đa, `max_tokens` tối đa, và thời gian chờ thượng nguồn sẽ được cung cấp sẵn trong `.env.example` và cho phép người vận hành điều chỉnh theo cấu hình phần cứng thực tế.
- **Đếm token từ dịch vụ suy luận**: Số lượng token đầu vào và đầu ra ưu tiên lấy trực tiếp từ phản hồi của dịch vụ suy luận; trong trường hợp dịch vụ suy luận không cung cấp thông tin token cho một số chế độ, hệ thống ghi nhận tường minh là không khả dụng (`null`/`N/A`) thay vì giả mạo dữ liệu.
- **Cách tính tải làm nóng (Warm-up)**: Mỗi bài kiểm tra benchmark mặc định hỗ trợ số lượng yêu cầu warm-up có thể cấu hình (mặc định lớn hơn hoặc bằng 1 cho các đợt đo chính thức, có thể đặt về 0 khi kiểm thử đặc biệt và phải ghi rõ trong siêu dữ liệu) để tách biệt hiệu ứng khởi động lạnh khỏi trạng thái ổn định.
- **Mô hình tải vòng kín cho MVP**: Công cụ benchmark trong MVP chỉ hỗ trợ mô hình phát tải vòng kín (closed-loop, cố định mức độ đồng thời $C$); mô hình phát tải vòng hở (open-loop arrival-rate / Poisson) nằm ngoài phạm vi MVP và phải được ghi chú minh bạch như một hạn chế phương pháp luận trong mọi báo cáo benchmark.
- **Kịch bản đo phần cứng GPU đa dạng**: Hiệu năng tuyệt đối (giá trị cụ thể của TTFT hay tokens/s) phụ thuộc mạnh vào dòng GPU, dung lượng VRAM và kích thước mô hình mà người vận hành chọn; do đó tiêu chí thành công tập trung vào độ chính xác của phép đo, tính tái tạo và khả năng so sánh có kiểm soát thay vì áp đặt một ngưỡng thông lượng phần cứng cố định.
- **Quyền truy cập mô hình mã nguồn mở**: Người vận hành có kết nối mạng để tải mô hình mã nguồn mở (hoặc đã tải sẵn mô hình vào thư mục bộ nhớ đệm cục bộ) và tự cung cấp token truy cập qua biến môi trường nếu chọn mô hình có cổng kiểm soát tải về.
