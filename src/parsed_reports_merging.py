import re
from typing import List, Tuple
from pathlib import Path
import json

# PageTextPreparation：年报页面文本规整与清洗工具
class PageTextPreparation:
    """
    负责按规则清洗和格式化页面块，处理表格、列表、脚注等连续分组。
    """

    def __init__(self, use_serialized_tables: bool = False, serialized_tables_instead_of_markdown: bool = False):
        """初始化，支持是否插入序列化表格。"""
        self.use_serialized_tables = use_serialized_tables
        self.serialized_tables_instead_of_markdown = serialized_tables_instead_of_markdown

    def process_reports(
        self, 
        reports_dir: Path = None, 
        reports_paths: List[Path] = None, 
        output_dir: Path = None
    ):
        """
        批量处理目录或路径列表下的报告，返回规整后报告列表，可选保存到输出目录。
        """
        # 保存所有处理后的报告对象；即使写入 output_dir，也会同时返回这份列表。
        all_reports = []
        
        # 如果传入的是目录，就自动收集目录下所有 JSON 报告文件。
        # 如果调用方已经传入 reports_paths，则可以跳过目录扫描，直接处理指定文件。
        if reports_dir:
            reports_paths = list(reports_dir.glob('*.json'))
        
        # 逐份报告处理。这里的输入通常来自 debug_data/01_parsed_reports。
        for report_path in reports_paths:
            # 读取 PDFParser/Docling 阶段生成的复杂结构化 JSON。
            with open(report_path, 'r', encoding='utf-8') as file:
                report_data = json.load(file)
            
            # process_report 会把复杂的 content/table/block 结构整理成：
            # {"chunks": None, "pages": [{"page": 页码, "text": 每页markdown风格文本}, ...]}
            full_report_text = self.process_report(report_data)

            # 保留原报告的 metainfo 元信息，比如 sha1、company_name 等；
            # content 则替换成规整后的按页文本结构，方便后续切块和检索。
            report = {"metainfo": report_data['metainfo'], "content": full_report_text}
            all_reports.append(report)
            
            # 如果指定了输出目录，就把规整后的报告保存成同名 JSON 文件。
            # 注意这里输出的仍然是 JSON，不是 .md；只是 pages[*].text 内部是 markdown 风格文本。
            if output_dir:
                output_dir.mkdir(parents=True, exist_ok=True)
                with open(output_dir / report_path.name, 'w', encoding='utf-8') as file:
                    json.dump(report, file, indent=2, ensure_ascii=False)
        
        return all_reports
        
    def process_report(self, report_data):
        """
        处理单份报告，返回规整后的每页文本列表，若有修正会打印提示。
        """
        # 将当前正在处理的报告保存到实例变量中。
        # 后续 prepare_page_text/_get_table_by_id 等方法会通过 self.report_data 访问正文和表格。
        self.report_data = report_data

        # processed_pages 是最终输出的页面列表：
        # 每个元素形如 {"page": 1, "text": "该页整理后的markdown风格文本"}。
        processed_pages = []

        # 下面两个变量用于统计 _clean_text 修复了多少 Docling/PDF 字体解析残留字符。
        total_corrections = 0
        corrections_list = []

        # 输入 report_data["content"] 在解析阶段已经按页组织。
        # 这里逐页处理，每一页单独生成一段适合 RAG 的文本。
        for page_content in self.report_data["content"]:  # 取出每页的内容
            page_number = page_content["page"]

            # prepare_page_text 是核心规整步骤：
            # 1. 根据页码取出该页 blocks；
            # 2. 过滤掉不适合 RAG 的 block，例如图片、页脚；
            # 3. 根据 block 类型拼接标题、段落、列表、表格、脚注；
            # 4. 表格 block 会通过 table_id 找到真正表格，并渲染成 markdown 或 serialized text。
            page_text = self.prepare_page_text(page_number)

            # 清理 PDF 解析中残留的字体命令/特殊 glyph，例如 /one.tnum、glyph<...> 等。
            # cleaned_text 才是最后写入 merged report 的页面文本。
            cleaned_text, corrections_count, corrections = self._clean_text(page_text)
            total_corrections += corrections_count
            corrections_list.extend(corrections)

            # 将当前页规整成统一结构。后续 text_splitter 会读取 content.pages[*].text 来切 chunk。
            page_data = {
                "page": page_number,
                "text": cleaned_text
            }
            processed_pages.append(page_data)
        
        # 如果清理阶段确实替换过异常字符，就打印前 30 个修正样例，方便调试解析质量。
        if total_corrections > 0:
            print(
                f"Fixed {total_corrections} occurrences in the file "
                f"{self.report_data['metainfo']['sha1_name']}"
            )
            print(corrections_list[:30])
        
        # chunks 先置为 None，因为当前 merge 阶段只负责生成每页文本；
        # 真正的 chunk 切分会在后续 TextSplitter.split_all_reports 阶段完成。
        processed_report = {
            "chunks": None,
            "pages": processed_pages
        }
        
        return processed_report

    def prepare_page_text(self, page_number):
        """主流程：处理页面块并组装为字符串。"""
        # 先从当前报告 self.report_data 中找到指定页码对应的页面对象。
        # 页面对象一般形如 {"page": 3, "content": [...], "page_dimensions": {...}}。
        page_data = self._get_page_data(page_number)

        # 如果页不存在，或者该页没有 content 字段，说明没有可拼接的正文块，直接返回空字符串。
        if not page_data or "content" not in page_data:
            return ""

        # blocks 是该页上的结构化内容块列表。
        # 每个 block 可能是标题、普通文本、列表项、表格引用、图片引用、脚注等。
        blocks = page_data["content"]

        # 先过滤掉不需要进入 RAG 文本的块，例如 picture、page_footer。
        filtered_blocks = self._filter_blocks(blocks)

        # 再根据 block 类型应用格式化规则：
        # 标题转成 markdown 标题，列表项转成 markdown list，
        # 表格引用通过 table_id 找到真实表格并渲染成 markdown/serialized 文本。
        final_blocks = self._apply_formatting_rules(filtered_blocks)

        # 去掉整页首尾多余空白，避免拼接后的页面文本开头或结尾过于松散。
        if final_blocks:
            final_blocks[0] = final_blocks[0].lstrip()
            final_blocks[-1] = final_blocks[-1].rstrip()

        # 将格式化后的多个文本块用换行合并，得到该页最终的 markdown 风格文本。
        return "\n".join(final_blocks)

    def _get_page_data(self, page_number):
        """根据页码返回页面字典。"""
        # self.report_data["content"] 是解析阶段得到的页面列表。
        # 这里用 get 做保护：如果 content 缺失，就按空列表处理。
        all_pages = self.report_data.get("content", [])

        # 逐页查找 page 字段等于目标页码的页面对象。
        for page in all_pages:
            if page.get("page") == page_number:
                return page

        # 找不到对应页码时返回 None，由 prepare_page_text 决定如何处理。
        return None

    def _filter_blocks(self, blocks):
        """移除不需要的块类型，如页脚、图片。"""
        ignored_types = {"page_footer", "picture"}
        filtered_blocks = []
        for block in blocks:
            block_type = block.get("type")
            if block_type in ignored_types:
                continue
            filtered_blocks.append(block)
        return filtered_blocks
    
    def _clean_text(self, text):
        """用正则清洗文本，统计修正次数。"""
        command_mapping = {
            'zero': '0',
            'one': '1', 
            'two': '2',
            'three': '3',
            'four': '4',
            'five': '5',
            'six': '6',
            'seven': '7',
            'eight': '8',
            'nine': '9',
            'period': '.',
            'comma': ',',
            'colon': ":",
            'hyphen': "-",
            'percent': '%',
            'dollar': '$',
            'space': ' ',
            'plus': '+',
            'minus': '-',
            'slash': '/',
            'asterisk': '*',
            'lparen': '(',
            'rparen': ')',
            'parenright': ')',
            'parenleft': '(',
            'wedge.1_E': '',
        }

        recognized_commands = "|".join(command_mapping.keys())
        slash_command_pattern = rf"/({recognized_commands})(\.pl\.tnum|\.tnum\.pl|\.pl|\.tnum|\.case|\.sups)"

        occurrences_amount = len(re.findall(slash_command_pattern, text))
        occurrences_amount += len(re.findall(r'glyph<[^>]*>', text))
        occurrences_amount += len(re.findall(r'/([A-Z])\.cap', text))

        corrections = []

        def replace_command(match):
            base_command = match.group(1)
            replacement = command_mapping.get(base_command)
            if replacement is not None:
                corrections.append((match.group(0), replacement))
            return replacement if replacement is not None else match.group(0)

        def replace_glyph(match):
            corrections.append((match.group(0), ''))
            return ''

        def replace_cap(match):
            original = match.group(0)
            replacement = match.group(1)
            corrections.append((original, replacement))
            return replacement

        text = re.sub(slash_command_pattern, replace_command, text)
        text = re.sub(r'glyph<[^>]*>', replace_glyph, text)
        text = re.sub(r'/([A-Z])\.cap', replace_cap, text)

        return text, occurrences_amount, corrections
    
    def _block_ends_with_colon(self, block):
        """判断块文本是否以冒号结尾，仅针对特定类型。"""
        block_type = block.get("type")
        text = block.get("text", "").rstrip()
        if block_type in {"text", "caption", "section_header", "paragraph"}:
            return text.endswith(":")
        return False

    def _apply_formatting_rules(self, blocks):
        """按格式化规则处理块，合并表格、列表、脚注等。"""
        page_header_in_first_3 = False
        section_header_in_first_3 = False
        for blk in blocks[:3]:
            if blk["type"] == "page_header":
                page_header_in_first_3 = True
            if blk["type"] == "section_header":
                section_header_in_first_3 = True

        final_blocks = []
        first_section_header_index = 0

        i = 0
        n = len(blocks)

        while i < n:
            block = blocks[i]
            block_type = block.get("type")
            text = block.get("text", "").strip()

            # Handle headers
            if block_type == "page_header":
                prefix = "\n# " if i < 3 else "\n## "
                final_blocks.append(f"{prefix}{text}\n")
                i += 1
                continue

            if block_type == "section_header":
                first_section_header_index += 1
                if (
                    first_section_header_index == 1
                    and i < 3
                    and not page_header_in_first_3
                ):
                    prefix = "\n# "
                else:
                    prefix = "\n## "
                final_blocks.append(f"{prefix}{text}\n")
                i += 1
                continue

            if block_type == "paragraph":
                if self._block_ends_with_colon(block) and i + 1 < n:
                    next_block_type = blocks[i + 1].get("type")
                    if next_block_type not in ("table", "list_item"):
                        final_blocks.append(f"\n### {text}\n")
                        i += 1
                        continue
                else:
                    final_blocks.append(f"\n### {text}\n")
                    i += 1
                    continue

            # Handle table groups
            if block_type == "table" or (
                self._block_ends_with_colon(block)
                and i + 1 < n
                and blocks[i + 1].get("type") == "table"
            ):
                group_blocks = []
                header_for_table = None
                if self._block_ends_with_colon(block) and i + 1 < n:
                    header_for_table = block
                    table_block = blocks[i + 1]
                    i += 2
                else:
                    table_block = block
                    i += 1

                if header_for_table:
                    group_blocks.append(header_for_table)
                group_blocks.append(table_block)

                footnote_candidates_start = i
                if i < n:
                    maybe_text_block = blocks[i]
                    if maybe_text_block.get("type") == "text":
                        if (i + 1 < n) and (blocks[i + 1].get("type") == "footnote"):
                            group_blocks.append(maybe_text_block)
                            i += 1

                while i < n and blocks[i].get("type") == "footnote":
                    group_blocks.append(blocks[i])
                    i += 1

                group_text = self._render_table_group(group_blocks)
                final_blocks.append(group_text)
                continue

            # Handle list groups
            if block_type == "list_item" or (
                self._block_ends_with_colon(block)
                and i + 1 < n
                and blocks[i + 1].get("type") == "list_item"
            ):
                group_blocks = []
                if self._block_ends_with_colon(block) and i + 1 < n:
                    header_for_list = block
                    i += 1
                    group_blocks.append(header_for_list)

                while i < n and blocks[i].get("type") == "list_item":
                    group_blocks.append(blocks[i])
                    i += 1

                if i < n and blocks[i].get("type") == "text":
                    if (i + 1 < n) and (blocks[i + 1].get("type") == "footnote"):
                        group_blocks.append(blocks[i])
                        i += 1

                while i < n and blocks[i].get("type") == "footnote":
                    group_blocks.append(blocks[i])
                    i += 1

                group_text = self._render_list_group(group_blocks)
                final_blocks.append(group_text)
                continue

            # Handle normal blocks
            if block_type in (
                "text",
                "caption",
                "footnote",
                "checkbox_selected",
                "checkbox_unselected",
                "formula",
            ):
                if not text.strip():
                    i += 1
                    continue
                else:
                    final_blocks.append(f"{text}\n")
                    i += 1
                continue

            raise ValueError(f"Unknown block type: {block_type}")

        return final_blocks

    def _render_table_group(self, group_blocks):
        """Render table group with optional header, text and footnotes."""
        chunk = []
        for blk in group_blocks:
            blk_type = blk.get("type")
            blk_text = blk.get("text", "").strip()
            if blk_type in {"text", "caption", "section_header", "paragraph"}:
                chunk.append(f"{blk_text}\n")

            elif blk_type == "table":
                table_id = blk.get("table_id")
                if table_id is None:
                    continue
                table_markdown = self._get_table_by_id(table_id)
                chunk.append(f"{table_markdown}\n")

            elif blk_type == "footnote":
                chunk.append(f"{blk_text}\n")

            elif blk_type == "text":
                chunk.append(f"{blk_text}\n")

            else:
                raise ValueError(f"Unexpected block type in table group: {blk_type}")

        return "\n" + "".join(chunk) + "\n"

    def _render_list_group(self, group_blocks):
        """Render list group with optional header, text and footnotes."""
        chunk = []
        for blk in group_blocks:
            blk_type = blk.get("type")
            blk_text = blk.get("text", "").strip()
            if blk_type in {"text", "caption", "section_header", "paragraph"}:
                chunk.append(f"{blk_text}\n")

            elif blk_type == "list_item":
                chunk.append(f"- {blk_text}\n")

            elif blk_type == "footnote":
                chunk.append(f"{blk_text}\n")

            elif blk_type == "checkbox_selected":
                chunk.append(f"[x] {blk_text}\n")

            elif blk_type == "checkbox_unselected":
                chunk.append(f"[ ] {blk_text}\n")

            else:
                chunk.append(f"{blk_text}\n")

        return "\n" + "".join(chunk) + "\n"

    def _get_table_by_id(self, table_id):
        """Get table representation by ID from report data.
        Returns markdown or serialized text based on configuration."""
        for t in self.report_data.get("tables", []):
            if t.get("table_id") == table_id:
                if self.use_serialized_tables:
                    return self._get_serialized_table_text(t, self.serialized_tables_instead_of_markdown)
                return t.get("markdown", "")
        raise ValueError(f"Table with ID={table_id} not found in report_data!")
    
    def _get_serialized_table_text(self, table, serialized_tables_instead_of_markdown):
        """Convert serialized table format to text string.
        
        Args:
            table: Table object containing serialized data
            
        Returns:
            String containing concatenated information blocks or markdown as fallback
        """
        if not table.get("serialized"):
            return table.get("markdown", "")
            
        info_blocks = table["serialized"].get("information_blocks", [])
        text_blocks = [block["information_block"] for block in info_blocks]
        serialized_text = "\n".join(text_blocks)
        if serialized_tables_instead_of_markdown:
            return serialized_text
        else:
            markdown = table.get("markdown", "")
            combined_text = f"{markdown}\nDescription of the table entities:\n{serialized_text}"
            return combined_text

    def export_to_markdown(self, reports_dir: Path, output_dir: Path):
        """Export processed reports to markdown files.
        
        Args:
            reports_dir: Directory containing JSON report files
            output_dir: Directory where markdown files will be saved
        """
        # 确保 markdown 输出目录存在；parents=True 会自动创建缺失的上级目录。
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 遍历输入目录下的所有已解析报告 JSON。
        # 这里的 reports_dir 通常是 debug_data/01_parsed_reports。
        for report_path in reports_dir.glob("*.json"):
            # 读取单份报告的原始解析 JSON。
            with open(report_path, 'r', encoding='utf-8') as f:
                report_data = json.load(f)
            
            # 复用 process_report 的规整逻辑，把复杂 blocks 转成按页组织的 markdown 风格文本。
            # 注意这里不读取 02_merged_reports，而是重新从原始 parsed report 生成一遍页面文本。
            processed_report = self.process_report(report_data)
            
            # document_text 是整份报告最终写入 .md 文件的内容。
            # 每一页之间用 markdown 分隔线 --- 隔开，并加上 Page 标题，方便人工定位页码。
            document_text = ""
            for page in processed_report['pages']:
                document_text += f"\n\n---\n\n# Page {page['page']}\n\n"
                document_text += page['text']
            
            # 使用报告的 sha1_name 作为 markdown 文件名，和 JSON/FAISS 等中间产物保持一致。
            report_name = report_data['metainfo']['sha1_name']
            with open(output_dir / f"{report_name}.md", "w", encoding="utf-8") as f:
                # 将整份报告的 markdown 文本一次性写入文件。
                f.write(document_text)
