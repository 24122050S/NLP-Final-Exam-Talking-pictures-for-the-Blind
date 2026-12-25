# ACL Short Paper Build Guide (`reports/acl_short_paper/`)

> Tuân thủ [LM-code_requirements.pdf](../../LM-code_requirements.pdf) (Mục III):
> - **Template:** ACL – Short Paper (`https://github.com/acl-org/acl-style-files`)
> - **Ngôn ngữ:** Tiếng Anh
> - **Độ dài nội dung chính:** Tối đa **4 trang** (không tính *References* và *Appendix*)

## Cách biên dịch ra PDF trên Overleaf (3 bước, mất 1 phút)
1. Tải 2 tệp định dạng chính thức **`acl.sty`** và **`acl_natbib.bst`** từ `https://github.com/acl-org/acl-style-files`.
2. Tạo dự án mới trên Overleaf và upload:
   - `main.tex` và `references.bib` trong thư mục này
   - `acl.sty` và `acl_natbib.bst` vừa tải
   - Thư mục `charts/` (copy từ `reports/charts/`, ít nhất gồm `unified_team_ablation.png`)
3. Chọn compiler **`pdfLaTeX`** → bấm **Recompile** để xuất PDF.

## Hai điểm nhỏ cần điền trước khi nộp PDF cuối cùng
1. Thay `[INSERT_GOOGLE_DRIVE_LINK_HERE]` ở **Section 9** bằng link Google Drive chung chứa gói mã nguồn, `Dataset/`, checkpoints (`B1`, `E1`, `E2`, `E3`) và notebooks.
2. *(Tùy chọn)* Thêm citation bài báo gốc từ cột *Notes* của lớp vào `references.bib` + Section 3 nếu đề tài có ghi URL paper gốc.
