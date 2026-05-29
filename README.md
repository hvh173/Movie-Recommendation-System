# Nền tảng - Python / Flask Web
# Đề tài: Movie Recommendation System

- **Họ và tên**: Hoàng Việt Hà

## Giới thiệu

Đây là hệ thống gợi Content-Based Filtering được xây dựng bằng **Python** và triển khai dưới dạng ứng dụng web với **Flask**. Hệ thống sẽ phân tích các đặc điểm của bộ phim (như thể loại, nội dung tóm tắt, từ khóa, tiêu đề) từ tập dữ liệu TMDB để đề xuất các bộ phim tương tự.


## Tính năng chính

1. **Tiền xử lý và Làm sạch dữ liệu (Data Preprocessing):**
   * Làm sạch và chuẩn hóa tập dữ liệu TMDB Movie Dataset.
   * Xử lý dữ liệu rác, xử lý giá trị khuyết thiếu (Missing values) bằng kỹ thuật thay thế hoặc loại bỏ.
   * Chuyển đổi và vector hóa dữ liệu văn bản thành các vector số học.

2. **Hệ thống Gợi ý (Recommendation Engine):**
   * Áp dụng thuật toán **TF-IDF** để trích xuất đặc trưng văn bản và **Cosine Similarity** để tính toán độ tương đồng.
   * Xây dựng lớp tính toán lười (Lazy Calculation) giúp tối ưu hóa bộ nhớ (RAM), khắc phục lỗi tràn bộ nhớ khi tính toán ma trận với dữ liệu lớn.
   * Gợi ý top 5 bộ phim có nội dung tương đồng nhất với phim người dùng chọn.

3. **Giao diện người dùng (Web UI):**
   * Cho phép người dùng nhập tên phim cần tìm, đề xuất nội dung tìm kiếm.
   * Hiển thị danh sách gợi ý dưới dạng thẻ trực quan gồm: Tiêu đề, năm phát hành, thể loại, điểm đánh giá và mô tả ngắn.

## Công nghệ và Thư viện sử dụng

* **Ngôn ngữ:** Python
* **Xử lý dữ liệu:** `pandas`, `numpy`
* **Machine Learning:** `scikit-learn` (`TfidfVectorizer`, `cosine_similarity`)
* **Web Framework:** Flask
* **Frontend:** HTML, CSS

## Giao diện Web
<img width="866" height="511" alt="image" src="https://github.com/user-attachments/assets/612fd6f5-1170-401c-aab9-03e49fe28ffc" />

<img width="866" height="673" alt="image" src="https://github.com/user-attachments/assets/39d3a458-e40c-447e-8d57-0df10109ce9d" />

