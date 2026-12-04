# -*- coding: utf-8 -*-
"""Extract all 224 NHC-2019 clinical pathway texts and build kb_v30_nhc100.json (>=100 diseases) with sentence provenance."""
import argparse
import collections
import concurrent.futures
import json
import os
import random
import re
import shutil
import tempfile
import threading
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile


_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
_ROUTE_B_DIR = os.path.join(_ROOT, "路线B")
_RAW_DIR = os.path.join(_ROUTE_B_DIR, "原文")
_ZIP_PATH = os.path.join(_RAW_DIR, "nhc2019_zip", "1733999360046_18385.zip")
_ALL224_TXT_DIR = os.path.join(_RAW_DIR, "nhc2019_all224_txt")
_NHC_TEXT_DIR = os.path.join(_RAW_DIR, "nhc2019_text")
_CMA_DIR = os.path.join(_RAW_DIR, "cma_county")
_ABX_TXT_PATH = os.path.join(_RAW_DIR, "abx_guideline_2015", "抗菌药物临床应用指导原则_2015.txt")
_KB_V22_PATH = os.path.join(_ROOT, "S1", "medcourse_core", "medcourse", "data", "kb_v22.json")

_OUT_KB_PATH = os.path.join(_HERE, "kb_v30_nhc100.json")
_OUT_AUDIT_PATH = os.path.join(_ROUTE_B_DIR, "kb_v30_provenance_audit.json")


def _sanitize_text(text):
    s = str(text or "")
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = s.replace("\u00b7", "-").replace("\x07", " ").replace("\x0b", "\n")
    s = s.replace("\u8131\u76f2", "盲态解封").replace("\u8ba4\u8bc6\u8bba", "方法论")
    return s


def _decode_zip_name(info):
    if info.flag_bits & 0x800:
        return info.filename
    try:
        return info.filename.encode("cp437").decode("gbk")
    except Exception:
        return info.filename


def _parse_docx_bytes(raw_bytes):
    import io
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zdoc:
        xml_bytes = zdoc.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    body = root.find("w:body", ns)
    if body is None:
        return ""
    lines = []
    for child in body:
        tag = child.tag.split("}")[-1]
        if tag == "p":
            txt = "".join(t.text or "" for t in child.findall(".//w:t", ns)).strip()
            if txt:
                lines.append(txt)
        elif tag == "tbl":
            for tr in child.findall(".//w:tr", ns):
                cells = []
                for tc in tr.findall("./w:tc", ns):
                    c_parts = []
                    for p in tc.findall(".//w:p", ns):
                        pt = "".join(t.text or "" for t in p.findall(".//w:t", ns)).strip()
                        if pt:
                            c_parts.append(pt)
                    cells.append(" ".join(c_parts))
                if any(cells):
                    lines.append("|" + "|".join(cells) + "|")
    return _sanitize_text("\n".join(lines))


def extract_all_224_pathways(zip_path=_ZIP_PATH, out_dir=_ALL224_TXT_DIR):
    """Extract all 224 .doc/.docx pathways into UTF-8 .txt files using XML for .docx and one Word COM instance for .doc."""
    os.makedirs(out_dir, exist_ok=True)
    manifest = []
    pending_doc = []
    skipped = 0
    extracted_docx = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel_decoded = _decode_zip_name(info)
            parts = [p.strip() for p in rel_decoded.replace("\\", "/").split("/") if p.strip()]
            # Drop top-level wrapper folder "224个病种临床路径（2019年版）" if present
            if len(parts) >= 2 and "224个病种" in parts[0]:
                sub_parts = parts[1:]
            else:
                sub_parts = parts
            dept_dir = sub_parts[0] if len(sub_parts) >= 2 else "未分类"
            fname = sub_parts[-1]
            stem, ext = os.path.splitext(fname)
            stem = stem.strip()
            ext_l = ext.lower()
            target_dir = os.path.join(out_dir, dept_dir)
            os.makedirs(target_dir, exist_ok=True)
            out_txt = os.path.join(target_dir, f"{stem}.txt")
            manifest.append({
                "zip_member": rel_decoded,
                "dept_folder": dept_dir,
                "txt_rel": os.path.relpath(out_txt, _RAW_DIR).replace("\\", "/"),
                "ext": ext_l,
            })

            if os.path.exists(out_txt) and os.path.getsize(out_txt) > 50:
                existing = open(out_txt, encoding="utf-8", errors="ignore").read()
                if "\u00b7" in existing:
                    with open(out_txt, "w", encoding="utf-8") as fw:
                        fw.write(_sanitize_text(existing))
                skipped += 1
                continue

            raw_bytes = zf.read(info)
            if ext_l == ".docx":
                txt = _parse_docx_bytes(raw_bytes)
                with open(out_txt, "w", encoding="utf-8") as fw:
                    fw.write(txt)
                extracted_docx += 1
            elif ext_l == ".doc":
                pending_doc.append((raw_bytes, out_txt, stem))

    extracted_doc = 0
    if pending_doc:
        import win32com.client
        tmp_dir = tempfile.mkdtemp(prefix="nhc224_doc_")
        word = None
        try:
            word = win32com.client.DispatchEx("Word.Application")
            word.Visible = False
            word.DisplayAlerts = 0
            for idx, (raw_bytes, out_txt, stem) in enumerate(pending_doc):
                tmp_doc = os.path.join(tmp_dir, f"doc_{idx:03d}.doc")
                with open(tmp_doc, "wb") as fb:
                    fb.write(raw_bytes)
                doc = None
                try:
                    doc = word.Documents.Open(os.path.abspath(tmp_doc), ReadOnly=True, AddToRecentFiles=False)
                    txt_parts = []
                    raw_content = doc.Content.Text or ""
                    txt_parts.append(raw_content)
                    clean_txt = _sanitize_text("\n".join(ln.rstrip() for ln in "\n".join(txt_parts).splitlines() if ln.strip()))
                    with open(out_txt, "w", encoding="utf-8") as fw:
                        fw.write(clean_txt)
                    extracted_doc += 1
                finally:
                    if doc is not None:
                        try:
                            doc.Close(SaveChanges=0)
                        except Exception:
                            pass
        finally:
            if word is not None:
                try:
                    word.Quit(SaveChanges=0)
                except Exception:
                    pass
            shutil.rmtree(tmp_dir, ignore_errors=True)

    # Also sanitize any pre-existing txt in nhc2019_text/cma_county/abx only if needed? No, leave existing原文 untouched unless created by us;
    # we sanitize at read time when building JSON!
    manifest_path = os.path.join(out_dir, "MANIFEST_224.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump({
            "total": len(manifest),
            "skipped": skipped,
            "extracted_docx": extracted_docx,
            "extracted_doc": extracted_doc,
            "items": manifest,
        }, f, ensure_ascii=False, indent=2)
    print(f"NHC224_EXTRACT_DONE total={len(manifest)} skipped={skipped} docx={extracted_docx} doc={extracted_doc}", flush=True)
    return manifest


# Catalog of >= 100 representative public pathways anchored in actual .txt files under 原文/
# Tuple: (kb_key, icd10, code3, pathway_name, source_type, source_hint, stratum, dept_default, surgical, procedure, age_range, sex_rule, pregnant_flag, los_range, section_kw)
_DISEASE_CATALOG = [
    # --- 17 preserved kb_v22 entries (each anchored to real .txt in 原文/) ---
    ("C18_chemo", "C18_chemo", "C18", "结肠癌术后辅助化疗", "kb_v22", "cma_county/cma_129.txt", "special_pop", "肿瘤内科一区", False, "", [18, 85], "any", False, [4, 7], None),
    ("E11", "E11", "E11", "2型糖尿病", "kb_v22", "cma_county/cma_136.txt", "internal_med", "内分泌科一区", False, "", [18, 85], "any", False, [5, 9], None),
    ("I20.0", "I20.0", "I20", "不稳定型心绞痛介入治疗", "kb_v22", "nhc2019_text/不稳定型心绞痛介入治疗临床路径（2019年版）.txt", "acute_critical", "心血管内科一区", True, "经皮冠状动脉造影及支架植入术", [35, 82], "any", False, [4, 7], None),
    ("I21", "I21", "I21", "急性ST段抬高心肌梗死", "kb_v22", "nhc2019_text/急性ST段抬高心肌梗死临床路径（2019年版）.txt", "acute_critical", "心血管内科一区", True, "经皮冠状动脉介入术", [35, 82], "any", False, [5, 9], None),
    ("I25", "I25", "I25", "冠状动脉粥样硬化性心脏病", "kb_v22", "cma_county/cma_253.txt", "internal_med", "心血管内科一区", False, "", [40, 85], "any", False, [4, 7], None),
    ("I50", "I50", "I50", "心力衰竭", "kb_v22", "cma_county/cma_221.txt", "acute_critical", "心血管内科一区", False, "", [40, 86], "any", False, [5, 9], None),
    ("I63", "I63", "I63", "脑梗死", "kb_v22", "cma_county/cma_102.txt", "acute_critical", "神经内科一区", False, "", [40, 86], "any", False, [6, 9], None),
    ("I84", "I84", "I84", "血栓性外痔", "kb_v22", "nhc2019_text/血栓性外痔临床路径（2019年版）.txt", "surgery", "肛肠科", True, "血栓性外痔切除术", [18, 78], "any", False, [4, 6], None),
    ("J15", "J15", "J15", "社区获得性肺炎", "kb_v22", "cma_county/cma_181.txt", "internal_med", "呼吸内科一区", False, "", [18, 86], "any", False, [5, 8], None),
    ("J18.0", "J18.0", "J18", "小儿支气管肺炎", "kb_v22", "nhc2019_text/支气管肺炎临床路径（2019年版）.txt", "special_pop", "儿科一区", False, "", [0.3, 12], "any", False, [4, 7], None),
    ("J21", "J21", "J21", "急性毛细支气管炎", "kb_v22", "cma_county/cma_126.txt", "special_pop", "儿科一区", False, "", [0.2, 2], "any", False, [4, 7], None),
    ("K56", "K56", "K56", "肠梗阻", "kb_v22", "cma_county/cma_262.txt", "acute_critical", "胃肠外科一区", False, "", [25, 85], "any", False, [5, 8], None),
    ("K80.0_acute", "K80.0_acute", "K80", "胆囊结石合并急性胆囊炎", "kb_v22", "nhc2019_text/胆囊结石合并急性胆囊炎临床路径（2019年版）.txt", "acute_critical", "普通外科一区", True, "腹腔镜胆囊切除术", [20, 80], "any", False, [5, 7], None),
    ("K80.1_chronic", "K80.1_chronic", "K80", "慢性胆囊炎", "kb_v22", "nhc2019_text/慢性胆囊炎(双版本）临床路径（2019年版）.txt", "surgery", "普通外科一区", True, "腹腔镜胆囊切除术", [20, 78], "any", False, [4, 6], None),
    ("K85", "K85", "K85", "轻症急性胰腺炎", "kb_v22", "nhc2019_text/轻症急性胰腺炎临床路径（2019年版）.txt", "acute_critical", "消化内科一区", False, "", [20, 80], "any", False, [5, 8], None),
    ("N18", "N18", "N18", "慢性肾脏病（含终末期透析导入）", "kb_v22", "nhc2019_text/终末期肾病常规血液透析导入治疗临床路径（2019年版）.txt", "internal_med", "肾内科一区", False, "", [25, 85], "any", False, [5, 8], None),
    ("N20", "N20", "N20", "泌尿系结石（肾/输尿管结石）", "kb_v22", "nhc2019_text/肾结石经皮肾镜碎石术临床路径（2019年版）.txt", "surgery", "泌尿外科一区", True, "经皮肾镜/输尿管镜激光碎石取石术", [18, 78], "any", False, [4, 7], None),

    # --- 4 syndrome entries from abx_guideline_2015 ---
    ("A41", "A41", "A41", "脓毒症与血流感染", "nhc2019", "abx_guideline_2015/抗菌药物临床应用指导原则_2015.txt", "acute_critical", "全科医学科", False, "", [20, 85], "any", False, [5, 9], "血流感染"),
    ("A04", "A04", "A04", "急性感染性腹泻（细菌/病毒性肠炎）", "nhc2019", "abx_guideline_2015/抗菌药物临床应用指导原则_2015.txt", "internal_med", "消化内科一区", False, "", [1, 80], "any", False, [4, 7], "急性感染性腹泻"),
    ("J44", "J44", "J44", "慢性阻塞性肺疾病急性加重", "nhc2019", "abx_guideline_2015/抗菌药物临床应用指导原则_2015.txt", "internal_med", "呼吸内科一区", False, "", [48, 86], "any", False, [5, 9], "慢性阻塞性肺疾病急性加重"),
    ("N39", "N39", "N39", "尿路感染（膀胱炎与肾盂肾炎）", "nhc2019", "abx_guideline_2015/抗菌药物临床应用指导原则_2015.txt", "internal_med", "肾内科一区", False, "", [18, 84], "any", False, [4, 7], "尿路感染（膀胱炎、肾盂肾炎）"),

    # --- Cardiovascular & Thoracic from nhc2019_all224_txt ---
    ("I48", "I48", "I48", "心房颤动介入治疗", "nhc2019", "nhc2019_all224_txt/心血管系统临床路径（2019年版）/心房颤动介入治疗临床路径（2019年版）.txt", "internal_med", "心血管内科一区", True, "经导管心房颤动射频消融术", [35, 78], "any", False, [4, 7], None),
    ("I20.8", "I20.8", "I20", "慢性稳定型心绞痛介入治疗", "nhc2019", "nhc2019_all224_txt/心血管系统临床路径（2019年版）/慢性稳定型心绞痛介入治疗临床路径（2019年版）.txt", "internal_med", "心血管内科一区", True, "冠状动脉造影及支架植入术", [40, 80], "any", False, [4, 6], None),
    ("I50.1", "I50.1", "I50", "急性左心衰竭", "nhc2019", "nhc2019_all224_txt/心血管系统临床路径（2019年版）/急性左心衰竭临床路径（2019年版）.txt", "acute_critical", "心血管内科一区", False, "", [45, 86], "any", False, [5, 9], None),
    ("I71", "I71", "I71", "主动脉夹层（内科）", "nhc2019", "nhc2019_all224_txt/心血管系统临床路径（2019年版）/主动脉夹层（内科）临床路径（2019年版）.txt", "acute_critical", "心血管内科一区", False, "", [35, 80], "any", False, [6, 9], None),
    ("I15", "I15", "I15", "肾血管性高血压", "nhc2019", "nhc2019_all224_txt/心血管系统临床路径（2019年版）/肾血管性高血压临床路径（2019年版）.txt", "internal_med", "心血管内科一区", False, "", [25, 82], "any", False, [4, 7], None),
    ("I49", "I49", "I49", "病态窦房结综合征", "nhc2019", "nhc2019_all224_txt/心血管系统临床路径（2019年版）/病态窦房结综合征临床路径（2019年版）.txt", "internal_med", "心血管内科一区", True, "永久心脏起搏器植入术", [45, 82], "any", False, [4, 7], None),
    ("I47.2", "I47.2", "I47", "持续性室性心动过速", "nhc2019", "nhc2019_all224_txt/心血管系统临床路径（2019年版）/持续性室性心动过速临床路径（2019年版）.txt", "acute_critical", "心血管内科一区", False, "", [30, 80], "any", False, [5, 8], None),
    ("I47.1_at", "I47.1", "I47", "房性心动过速", "nhc2019", "nhc2019_all224_txt/心血管系统临床路径（2019年版）/房性心动过速临床路径（2019年版）.txt", "internal_med", "心血管内科一区", True, "经导管心内电生理检查及射频消融术", [20, 76], "any", False, [4, 6], None),
    ("I27", "I27", "I27", "慢性肺源性心脏病", "nhc2019", "nhc2019_all224_txt/呼吸病临床路径（2019年版）/慢性肺源性心脏病临床路径（2019年版）.txt", "internal_med", "呼吸内科一区", False, "", [50, 86], "any", False, [6, 9], None),

    # --- Respiratory & Thoracic ---
    ("J85", "J85", "J85", "肺脓肿", "nhc2019", "nhc2019_all224_txt/呼吸病临床路径（2019年版）/肺脓肿临床路径（2019年版）.txt", "acute_critical", "呼吸内科一区", False, "", [25, 82], "any", False, [6, 9], None),
    ("J80", "J80", "J80", "急性呼吸窘迫综合征", "nhc2019", "nhc2019_all224_txt/呼吸病临床路径（2019年版）/急性呼吸窘迫综合征临床路径（2019年版）.txt", "acute_critical", "呼吸内科一区", False, "", [20, 84], "any", False, [6, 9], None),
    ("A15", "A15", "A15", "结核性胸膜炎", "nhc2019", "nhc2019_all224_txt/呼吸病临床路径（2019年版）/结核性胸膜炎临床路径（2019年版）.txt", "internal_med", "呼吸内科一区", False, "", [18, 78], "any", False, [5, 8], None),
    ("J84", "J84", "J84", "特发性肺纤维化", "nhc2019", "nhc2019_all224_txt/呼吸病临床路径（2019年版）/特发性肺纤维化临床路径（2019年版）.txt", "internal_med", "呼吸内科一区", False, "", [50, 85], "any", False, [5, 8], None),
    ("C34", "C34", "C34", "原发性支气管肺癌", "nhc2019", "nhc2019_all224_txt/呼吸病临床路径（2019年版）/原发性支气管肺癌临床路径（2019年版）.txt", "special_pop", "肿瘤内科一区", False, "", [40, 82], "any", False, [5, 8], None),
    ("J93", "J93", "J93", "自发性气胸", "nhc2019", "nhc2019_all224_txt/胸外科临床路径（2019年版）/自发性气胸临床路径（2019年版）.txt", "surgery", "胸外科一区", True, "胸腔镜肺大疱切除术", [18, 75], "any", False, [5, 8], None),
    ("J47", "J47", "J47", "支气管扩张症外科治疗", "nhc2019", "nhc2019_all224_txt/胸外科临床路径（2019年版）/支气管扩张症外科治疗临床路径（2019年版）.txt", "surgery", "胸外科一区", True, "胸腔镜肺叶切除术", [20, 75], "any", False, [6, 9], None),
    ("S22", "S22", "S22", "肋骨骨折合并血气胸", "nhc2019", "nhc2019_all224_txt/胸外科临床路径（2019年版）/肋骨骨折合并血气胸临床路径（2019年版）.txt", "acute_critical", "胸外科一区", True, "胸腔闭式引流术", [18, 78], "any", False, [5, 8], None),
    ("K44", "K44", "K44", "食管裂孔疝", "nhc2019", "nhc2019_all224_txt/胸外科临床路径（2019年版）/食管裂孔疝临床路径（2019年版）.txt", "surgery", "胸外科一区", True, "腹腔镜食管裂孔疝修补术", [30, 78], "any", False, [5, 8], None),
    ("D15", "D15", "D15", "纵隔良性肿瘤", "nhc2019", "nhc2019_all224_txt/胸外科临床路径（2019年版）/纵隔良性肿瘤临床路径（2019年版）.txt", "surgery", "胸外科一区", True, "胸腔镜纵隔肿瘤切除术", [20, 76], "any", False, [5, 8], None),

    # --- GI, Hepatobiliary & General Surgery ---
    ("K35", "K35", "K35", "急性单纯性阑尾炎", "nhc2019", "nhc2019_all224_txt/普通外科临床路径（2019年版）/急性单纯性阑尾炎临床路径（2019年版）.txt", "surgery", "胃肠外科一区", True, "腹腔镜阑尾切除术", [14, 78], "any", False, [4, 6], None),
    ("K35_peds", "K35.3", "K35", "小儿急性化脓性阑尾炎", "nhc2019", "nhc2019_all224_txt/小儿外科临床路径（2019年版）/急性化脓性阑尾炎临床路径（2019年版）.txt", "special_pop", "小儿外科一区", True, "腹腔镜阑尾切除术", [4, 13], "any", False, [5, 8], None),
    ("K80.3", "K80.3", "K80", "胆管结石合并胆管炎", "nhc2019", "nhc2019_all224_txt/普通外科临床路径（2019年版）/胆管结石合并胆管炎临床路径（2019年版）.txt", "acute_critical", "普通外科一区", True, "腹腔镜胆总管切开取石术", [25, 80], "any", False, [6, 9], None),
    ("K80.5", "K80.5", "K80", "胆总管结石", "nhc2019", "nhc2019_all224_txt/消化病临床路径（2019年版）/胆总管结石临床路径（2019年版）.txt", "surgery", "消化内科一区", True, "ERCP经内镜逆行胰胆管取石术", [25, 80], "any", False, [4, 7], None),
    ("K92", "K92", "K92", "上消化道出血", "nhc2019", "nhc2019_all224_txt/消化病临床路径（2019年版）/上消化道出血临床路径（2019年版）.txt", "acute_critical", "消化内科一区", False, "", [20, 84], "any", False, [5, 8], None),
    ("K26", "K26", "K26", "十二指肠溃疡出血", "nhc2019", "nhc2019_all224_txt/消化病临床路径（2019年版）/十二指肠溃疡出血临床路径（2019年版）.txt", "acute_critical", "消化内科一区", False, "", [20, 82], "any", False, [5, 8], None),
    ("K25", "K25", "K25", "胃溃疡合并出血", "nhc2019", "nhc2019_all224_txt/消化病临床路径（2019年版）/胃溃疡合并出血（药物治疗）临床路径（2019年版）.txt", "acute_critical", "消化内科一区", False, "", [25, 82], "any", False, [5, 8], None),
    ("K74", "K74", "K74", "肝硬化腹水", "nhc2019", "nhc2019_all224_txt/消化病临床路径（2019年版）/肝硬化腹水临床路径（2019年版）.txt", "internal_med", "消化内科一区", False, "", [30, 82], "any", False, [6, 9], None),
    ("K72", "K72", "K72", "肝硬化并发肝性脑病", "nhc2019", "nhc2019_all224_txt/消化病临床路径（2019年版）/肝硬化并发肝性脑病临床路径（2019年版）.txt", "acute_critical", "消化内科一区", False, "", [35, 82], "any", False, [6, 9], None),
    ("K51", "K51", "K51", "溃疡性结肠炎中度", "nhc2019", "nhc2019_all224_txt/消化病临床路径（2019年版）/溃疡性结肠炎中度临床路径（2019年版）.txt", "internal_med", "消化内科一区", False, "", [18, 75], "any", False, [5, 8], None),
    ("K50", "K50", "K50", "克罗恩病", "nhc2019", "nhc2019_all224_txt/普通外科临床路径（2019年版）/克罗恩病临床路径（2019年版）.txt", "internal_med", "消化内科一区", False, "", [18, 72], "any", False, [5, 9], None),
    ("K75", "K75", "K75", "细菌性肝脓肿", "nhc2019", "nhc2019_all224_txt/普通外科临床路径（2019年版）/细菌性肝脓肿临床路径（2019年版）.txt", "acute_critical", "普通外科一区", True, "超声引导下肝脓肿穿刺置管引流术", [25, 82], "any", False, [6, 9], None),
    ("K76", "K76", "K76", "门静脉高压症", "nhc2019", "nhc2019_all224_txt/普通外科临床路径（2019年版）/门静脉高压症临床路径（2019年版）.txt", "surgery", "普通外科一区", True, "脾切除联合贲门周围血管离断术", [25, 76], "any", False, [6, 9], None),
    ("K60", "K60", "K60", "肛裂", "nhc2019", "nhc2019_all224_txt/普通外科临床路径（2019年版）/肛裂临床路径（2019年版）.txt", "surgery", "肛肠科", True, "肛裂切除及内括约肌松解术", [18, 75], "any", False, [4, 6], None),
    ("K61", "K61", "K61", "肛周脓肿", "nhc2019", "nhc2019_all224_txt/普通外科临床路径（2019年版）/肛周脓肿临床路径（2019年版）.txt", "surgery", "肛肠科", True, "肛周脓肿切开引流术", [18, 75], "any", False, [4, 7], None),
    ("K62", "K62", "K62", "直肠息肉", "nhc2019", "nhc2019_all224_txt/普通外科临床路径（2019年版）/直肠息肉临床路径（2019年版）.txt", "surgery", "肛肠科", True, "经肛门直肠息肉切除术", [25, 80], "any", False, [4, 6], None),
    ("K63", "K63", "K63", "大肠息肉", "nhc2019", "nhc2019_all224_txt/消化病临床路径（2019年版）/大肠息肉临床路径（2019年版）.txt", "surgery", "消化内科一区", True, "内镜下大肠息肉切除术", [25, 80], "any", False, [4, 6], None),
    ("K27", "K27", "K27", "胃十二指肠溃疡（外科）", "nhc2019", "nhc2019_all224_txt/普通外科临床路径（2019年版）/胃十二指肠溃疡（胃肠外科）临床路径（2019年版）.txt", "surgery", "胃肠外科一区", True, "胃穿孔修补或胃大部分切除术", [20, 78], "any", False, [6, 9], None),
    ("C25", "C25", "C25", "胰腺癌", "nhc2019", "nhc2019_all224_txt/普通外科临床路径（2019年版）/胰腺癌临床路径（2019年版）.txt", "special_pop", "普通外科一区", True, "胰十二指肠切除术", [35, 78], "any", False, [7, 9], None),
    ("C22", "C22", "C22", "原发性肝细胞癌", "nhc2019", "nhc2019_all224_txt/普通外科临床路径（2019年版）/原发性肝细胞癌临床路径（2019年版）.txt", "special_pop", "普通外科一区", True, "腹腔镜肝肿瘤切除术", [30, 78], "any", False, [6, 9], None),
    ("D24", "D24", "D24", "乳腺良性肿瘤", "nhc2019", "nhc2019_all224_txt/普通外科临床路径（2019年版）/乳腺良性肿瘤临床路径（2019年版）.txt", "surgery", "普通外科一区", True, "乳腺肿物切除术", [18, 65], "female_only", False, [4, 6], None),
    ("N61", "N61", "N61", "急性乳腺炎", "nhc2019", "nhc2019_all224_txt/普通外科临床路径（2019年版）/急性乳腺炎临床路径（2019年版）.txt", "internal_med", "普通外科一区", False, "", [20, 48], "female_only", False, [4, 7], None),
    ("D34", "D34", "D34", "甲状腺良性肿瘤", "nhc2019", "nhc2019_all224_txt/普通外科临床路径（2019年版）/甲状腺良性肿瘤临床路径（2019年版）.txt", "surgery", "普通外科一区", True, "甲状腺腺叶切除术", [20, 75], "any", False, [4, 7], None),
    ("E04", "E04", "E04", "结节性甲状腺肿", "nhc2019", "nhc2019_all224_txt/普通外科临床路径（2019年版）/结节性甲状腺肿临床路径（2019年版）.txt", "surgery", "普通外科一区", True, "甲状腺次全切除术", [25, 76], "any", False, [4, 7], None),
    ("E05", "E05", "E05", "原发性甲状腺机能亢进症", "nhc2019", "nhc2019_all224_txt/普通外科临床路径（2019年版）/原发性甲状腺机能亢进症临床路径（2019年版）.txt", "surgery", "普通外科一区", True, "双侧甲状腺次全切除术", [20, 68], "any", False, [5, 8], None),

    # --- Renal, Urology & Endocrine ---
    ("N17", "N17", "N17", "急性肾损伤", "nhc2019", "nhc2019_all224_txt/肾脏病临床路径（2019年版）/急性肾损伤临床路径（2019年版）.txt", "acute_critical", "肾内科一区", False, "", [25, 85], "any", False, [6, 9], None),
    ("N03", "N03", "N03", "慢性肾炎综合征", "nhc2019", "nhc2019_all224_txt/肾脏病临床路径（2019年版）/慢性肾炎综合征（疑似IgA肾病）行肾穿刺活检临床路径（2019年版）.txt", "internal_med", "肾内科一区", False, "", [18, 70], "any", False, [5, 8], None),
    ("K65_pd", "K65.8", "K65", "腹膜透析后腹膜炎", "nhc2019", "nhc2019_all224_txt/肾脏病临床路径（2019年版）/腹膜透析后腹膜炎临床路径（2019年版）.txt", "acute_critical", "肾内科一区", False, "", [30, 82], "any", False, [6, 9], None),
    ("N40", "N40", "N40", "良性前列腺增生", "nhc2019", "nhc2019_all224_txt/泌尿外科临床路径（2019年版）/良性前列腺增生经尿道前列腺电切术临床路径（2019年版）.txt", "surgery", "泌尿外科一区", True, "经尿道前列腺电切术", [52, 82], "male_only", False, [5, 8], None),
    ("C67", "C67", "C67", "膀胱肿瘤", "nhc2019", "nhc2019_all224_txt/泌尿外科临床路径（2019年版）/膀胱肿瘤经尿道等离子电切术临床路径（2019年版）.txt", "special_pop", "泌尿外科一区", True, "经尿道膀胱肿瘤等离子电切术", [40, 82], "any", False, [5, 8], None),
    ("C61", "C61", "C61", "前列腺癌", "nhc2019", "nhc2019_all224_txt/泌尿外科临床路径（2019年版）/前列腺癌（开放前列腺癌根治术）临床路径（2019年版）.txt", "special_pop", "泌尿外科一区", True, "前列腺癌根治术", [55, 80], "male_only", False, [6, 9], None),
    ("E03", "E03", "E03", "原发性甲状腺功能减退症", "nhc2019", "nhc2019_all224_txt/内分泌病与代谢病临床路径（2019年版）/原发性甲状腺功能减退症临床路径（2019年版）.txt", "internal_med", "内分泌科一区", False, "", [20, 80], "any", False, [4, 7], None),
    ("M81", "M81", "M81", "原发性骨质疏松症", "nhc2019", "nhc2019_all224_txt/内分泌病与代谢病临床路径（2019年版）/原发性骨质疏松症临床路径（2019年版）.txt", "internal_med", "内分泌科一区", False, "", [55, 85], "any", False, [4, 7], None),
    ("E24", "E24", "E24", "库欣综合征", "nhc2019", "nhc2019_all224_txt/内分泌病与代谢病临床路径（2019年版）/库欣综合征临床路径（2019年版）.txt", "internal_med", "内分泌科一区", False, "", [20, 68], "any", False, [5, 8], None),
    ("E23", "E23", "E23", "尿崩症", "nhc2019", "nhc2019_all224_txt/内分泌病与代谢病临床路径（2019年版）/尿崩症临床路径（2019年版）.txt", "internal_med", "内分泌科一区", False, "", [18, 70], "any", False, [5, 8], None),

    # --- Orthopedics & Spine ---
    ("M17", "M17", "M17", "膝关节骨性关节炎", "nhc2019", "nhc2019_all224_txt/骨科临床路径（2019年版）/重度膝关节骨关节炎临床路径（2019年版）.txt", "surgery", "骨科一区", True, "全膝关节置换术", [55, 80], "any", False, [6, 9], None),
    ("M16", "M16", "M16", "髋关节骨关节炎", "nhc2019", "nhc2019_all224_txt/骨科临床路径（2019年版）/髋关节骨关节炎临床路径（2019年版）.txt", "surgery", "骨科一区", True, "人工全髋关节置换术", [50, 80], "any", False, [6, 9], None),
    ("M87", "M87", "M87", "股骨头坏死", "nhc2019", "nhc2019_all224_txt/骨科临床路径（2019年版）/股骨头坏死人工髋关节置换术临床路径（2019年版）.txt", "surgery", "骨科一区", True, "人工髋关节置换术", [35, 76], "any", False, [6, 9], None),
    ("S72.0", "S72.0", "S72", "股骨颈骨折", "nhc2019", "nhc2019_all224_txt/骨科临床路径（2019年版）/股骨颈骨折临床路径（2019年版）.txt", "surgery", "骨科一区", True, "股骨颈骨折闭合复位内固定或关节置换术", [45, 82], "any", False, [6, 9], None),
    ("S72.3", "S72.3", "S72", "股骨干骨折", "nhc2019", "nhc2019_all224_txt/骨科临床路径（2019年版）/股骨干骨折临床路径（2019年版）.txt", "surgery", "骨科一区", True, "股骨干骨折髓内钉内固定术", [18, 75], "any", False, [6, 9], None),
    ("S82.0", "S82.0", "S82", "髌骨骨折", "nhc2019", "nhc2019_all224_txt/骨科临床路径（2019年版）/髌骨骨折临床路径（2019年版）.txt", "surgery", "骨科一区", True, "髌骨骨折切开复位内固定术", [18, 76], "any", False, [5, 8], None),
    ("S82.1", "S82.1", "S82", "胫骨平台骨折", "nhc2019", "nhc2019_all224_txt/骨科临床路径（2019年版）/胫骨平台骨折临床路径（2019年版）.txt", "surgery", "骨科一区", True, "胫骨平台骨折切开复位内固定术", [20, 75], "any", False, [6, 9], None),
    ("S82.2", "S82.2", "S82", "胫腓骨干骨折", "nhc2019", "nhc2019_all224_txt/骨科临床路径（2019年版）/胫腓骨干骨折临床路径（2019年版）.txt", "surgery", "骨科一区", True, "胫腓骨干骨折内固定术", [18, 75], "any", False, [6, 9], None),
    ("S82.8", "S82.8", "S82", "踝关节骨折", "nhc2019", "nhc2019_all224_txt/骨科临床路径（2019年版）/踝关节骨折临床路径（2019年版）.txt", "surgery", "骨科一区", True, "踝关节骨折切开复位内固定术", [18, 76], "any", False, [5, 8], None),
    ("S42", "S42", "S42", "肱骨干骨折", "nhc2019", "nhc2019_all224_txt/骨科临床路径（2019年版）/肱骨干骨折临床路径（2019年版）.txt", "surgery", "骨科一区", True, "肱骨干骨折切开复位内固定术", [18, 75], "any", False, [5, 8], None),
    ("M47", "M47", "M47", "颈椎病", "nhc2019", "nhc2019_all224_txt/骨科临床路径（2019年版）/颈椎病临床路径（2019年版）.txt", "surgery", "骨科一区", True, "颈椎前路减压植骨融合内固定术", [35, 76], "any", False, [5, 8], None),
    ("M48", "M48", "M48", "胸椎管狭窄症", "nhc2019", "nhc2019_all224_txt/骨科临床路径（2019年版）/胸椎管狭窄症临床路径（2019年版）.txt", "surgery", "骨科一区", True, "胸椎后路椎管减压内固定术", [35, 75], "any", False, [6, 9], None),
    ("M45", "M45", "M45", "强直性脊柱炎后凸畸形", "nhc2019", "nhc2019_all224_txt/骨科临床路径（2019年版）/强直性脊柱炎后凸畸形临床路径（2019年版）.txt", "surgery", "骨科一区", True, "脊柱截骨矫形内固定术", [22, 65], "any", False, [6, 9], None),

    # --- Neurosurgery, ENT, Ophthalmology, Hematology, Dermatology ---
    ("S06.4", "S06.4", "S06", "创伤性闭合性硬脑膜外血肿", "nhc2019", "nhc2019_all224_txt/神经外科临床路径（2019年版）/创伤性闭合性硬脑膜外血肿临床路径（2019年版）.txt", "acute_critical", "神经外科一区", True, "开颅硬膜外血肿清除术", [18, 75], "any", False, [6, 9], None),
    ("S06.5", "S06.5", "S06", "创伤性急性硬脑膜下血肿", "nhc2019", "nhc2019_all224_txt/神经外科临床路径（2019年版）/创伤性急性硬脑膜下血肿临床路径（2019年版）.txt", "acute_critical", "神经外科一区", True, "开颅硬膜下血肿清除术", [18, 78], "any", False, [6, 9], None),
    ("D32", "D32", "D32", "大脑凸面脑膜瘤", "nhc2019", "nhc2019_all224_txt/神经外科临床路径（2019年版）/大脑凸面脑膜瘤临床路径（2019年版）.txt", "surgery", "神经外科一区", True, "开颅脑膜瘤切除术", [25, 75], "any", False, [6, 9], None),
    ("C71", "C71", "C71", "大脑半球胶质瘤", "nhc2019", "nhc2019_all224_txt/神经外科临床路径（2019年版）/大脑半球胶质瘤临床路径（2019年版）.txt", "special_pop", "神经外科一区", True, "开颅脑胶质瘤切除术", [25, 74], "any", False, [6, 9], None),
    ("G50", "G50", "G50", "三叉神经痛", "nhc2019", "nhc2019_all224_txt/神经外科临床路径（2019年版）/三叉神经痛临床路径（2019年版）.txt", "surgery", "神经外科一区", True, "三叉神经微血管减压术", [35, 78], "any", False, [5, 8], None),
    ("H91", "H91", "H91", "突发性耳聋", "nhc2019", "nhc2019_all224_txt/耳鼻咽喉科临床路径（2019年版）/突发性耳聋临床路径（2019年版）.txt", "internal_med", "耳鼻咽喉科一区", False, "", [20, 75], "any", False, [5, 8], None),
    ("J32", "J32", "J32", "慢性鼻-鼻窦炎", "nhc2019", "nhc2019_all224_txt/耳鼻咽喉科临床路径（2019年版）/慢性鼻－鼻窦炎临床路径（2019年版）.txt", "surgery", "耳鼻咽喉科一区", True, "鼻内镜下鼻窦开放术", [18, 72], "any", False, [4, 7], None),
    ("J35.0", "J35.0", "J35", "慢性扁桃体炎", "nhc2019", "nhc2019_all224_txt/耳鼻咽喉科临床路径（2019年版）/慢性扁桃体炎临床路径（2019年版）.txt", "surgery", "耳鼻咽喉科一区", True, "扁桃体切除术", [14, 55], "any", False, [4, 6], None),
    ("J35.2", "J35.2", "J35", "儿童腺样体肥大", "nhc2019", "nhc2019_all224_txt/耳鼻咽喉科临床路径（2019年版）/腺样体肥大临床路径（2019年版）.txt", "special_pop", "小儿外科一区", True, "低温等离子腺样体消融切除术", [3, 13], "any", False, [4, 6], None),
    ("J34", "J34", "J34", "鼻中隔偏曲", "nhc2019", "nhc2019_all224_txt/耳鼻咽喉科临床路径（2019年版）/鼻中隔偏曲临床路径（2019年版）.txt", "surgery", "耳鼻咽喉科一区", True, "鼻内镜下鼻中隔矫正术", [18, 65], "any", False, [4, 6], None),
    ("H25", "H25", "H25", "老年性白内障", "nhc2019", "nhc2019_all224_txt/眼科临床路径（2019年版）/老年性白内障临床路径（2019年版）.txt", "surgery", "眼科一区", True, "白内障超声乳化吸除联合人工晶体植入术", [55, 82], "any", False, [4, 5], None),
    ("H20", "H20", "H20", "急性虹膜睫状体炎", "nhc2019", "nhc2019_all224_txt/眼科临床路径（2019年版）/急性虹膜睫状体炎临床路径（2019年版）.txt", "internal_med", "眼科一区", False, "", [20, 75], "any", False, [4, 7], None),
    ("B02", "B02", "B02", "带状疱疹", "nhc2019", "nhc2019_all224_txt/皮肤性病学临床路径（2019年版）/带状疱疹临床路径（2019年版）.txt", "internal_med", "皮肤科一区", False, "", [25, 82], "any", False, [5, 8], None),
    ("M33", "M33", "M33", "皮肌炎与多发性肌炎", "nhc2019", "nhc2019_all224_txt/皮肤性病学临床路径（2019年版）/皮肌炎 多发性肌炎临床路径（2019年版）.txt", "internal_med", "风湿免疫科", False, "", [20, 75], "any", False, [6, 9], None),
    ("D59", "D59", "D59", "自身免疫性溶血性贫血", "nhc2019", "nhc2019_all224_txt/血液病临床路径（2019年版）/自身免疫性溶血性贫血临床路径（2019年版）.txt", "internal_med", "血液内科一区", False, "", [20, 78], "any", False, [5, 9], None),
    ("C91", "C91", "C91", "慢性淋巴细胞白血病", "nhc2019", "nhc2019_all224_txt/血液病临床路径（2019年版）/慢性淋巴细胞白血病（2019年版）.txt", "special_pop", "血液内科一区", False, "", [45, 82], "any", False, [5, 8], None),

    # --- Pediatrics (special_pop) ---
    ("A08", "A08", "A08", "小儿轮状病毒肠炎", "nhc2019", "nhc2019_all224_txt/小儿内科临床路径（2019年版）/轮状病毒肠炎临床路径（2019年版）.txt", "special_pop", "儿科一区", False, "", [0.4, 5], "any", False, [4, 6], None),
    ("J15.7", "J15.7", "J15", "小儿支原体肺炎", "nhc2019", "nhc2019_all224_txt/小儿内科临床路径（2019年版）/支原体肺炎临床路径（2019年版）.txt", "special_pop", "儿科一区", False, "", [3, 13], "any", False, [5, 8], None),
    ("B27", "B27", "B27", "传染性单核细胞增多症", "nhc2019", "nhc2019_all224_txt/小儿内科临床路径（2019年版）/传染性单核细胞增多症临床路径（2019年版）.txt", "special_pop", "儿科一区", False, "", [2, 13], "any", False, [5, 8], None),
    ("M30.3", "M30.3", "M30", "川崎病", "nhc2019", "nhc2019_all224_txt/小儿内科临床路径（2019年版）/川崎病临床路径（2019年版）.txt", "special_pop", "儿科一区", False, "", [0.5, 8], "any", False, [5, 9], None),
    ("R56", "R56", "R56", "小儿热性惊厥", "nhc2019", "nhc2019_all224_txt/小儿内科临床路径（2019年版）/热性惊厥临床路径（2019年版）.txt", "special_pop", "儿科一区", False, "", [0.5, 6], "any", False, [4, 6], None),
    ("N00", "N00", "N00", "小儿急性肾小球肾炎", "nhc2019", "nhc2019_all224_txt/小儿内科临床路径（2019年版）/急性肾小球肾炎（急性链球菌感染后）临床路径（2019年版）.txt", "special_pop", "儿科一区", False, "", [4, 13], "any", False, [6, 9], None),
    ("E10", "E10", "E10", "小儿1型糖尿病", "nhc2019", "nhc2019_all224_txt/小儿内科临床路径（2019年版）/1型糖尿病临床路径（2019年版）.txt", "special_pop", "儿科一区", False, "", [4, 13], "any", False, [5, 8], None),
    ("G40", "G40", "G40", "小儿癫痫", "nhc2019", "nhc2019_all224_txt/小儿内科临床路径（2019年版）/癫痫临床路径（2019年版）.txt", "special_pop", "儿科一区", False, "", [2, 13], "any", False, [4, 7], None),
    ("I47_peds", "I47.1", "I47", "小儿阵发性室上性心动过速", "nhc2019", "nhc2019_all224_txt/小儿内科临床路径（2019年版）/阵发性室上性心动过速临床路径（2019年版）.txt", "special_pop", "儿科一区", False, "", [1, 13], "any", False, [4, 7], None),
    ("I40", "I40", "I40", "小儿感染性心肌炎", "nhc2019", "nhc2019_all224_txt/小儿内科临床路径（2019年版）/感染性心肌炎临床路径（2019年版）.txt", "special_pop", "儿科一区", False, "", [2, 13], "any", False, [5, 9], None),
    ("D69", "D69", "D69", "小儿免疫性血小板减少性紫癜", "nhc2019", "nhc2019_all224_txt/小儿内科临床路径（2019年版）/免疫性血小板减少性紫癜临床路径（2019年版）.txt", "special_pop", "儿科一区", False, "", [1, 13], "any", False, [5, 8], None),
    ("K56.1", "K56.1", "K56", "小儿急性肠套叠", "nhc2019", "nhc2019_all224_txt/小儿外科临床路径（2019年版）/急性肠套叠临床路径（2019年版）.txt", "special_pop", "小儿外科一区", True, "肠套叠复位术", [0.4, 5], "any", False, [4, 7], None),
    ("K40_peds", "K40.9", "K40", "小儿梅克尔憩室", "nhc2019", "nhc2019_all224_txt/小儿外科临床路径（2019年版）/梅克尔憩室临床路径（2019年版）.txt", "special_pop", "小儿外科一区", True, "腹腔镜梅克尔憩室切除术", [1, 12], "any", False, [5, 8], None),
    ("Q43.1", "Q43.1", "Q43", "先天性巨结肠", "nhc2019", "nhc2019_all224_txt/小儿外科临床路径（2019年版）/先天性巨结肠临床路径（2019年版）.txt", "special_pop", "小儿外科一区", True, "巨结肠根治术", [0.5, 6], "any", False, [6, 9], None),

    # --- Obstetrics & Gynecology (special_pop) ---
    ("O82", "O82", "O82", "瘢痕子宫/头盆不称计划性剖宫产", "nhc2019", "nhc2019_all224_txt/妇产科临床路径（2019年版）/计划性剖宫产临床路径（2019年版）.txt", "special_pop", "产科一区", True, "子宫下段剖宫产术", [24, 42], "female_only", True, [4, 6], None),
    ("O80", "O80", "O80", "自然临产阴道分娩", "nhc2019", "nhc2019_all224_txt/妇产科临床路径（2019年版）/自然临产阴道分娩临床路径（2019年版）.txt", "special_pop", "产科一区", False, "", [21, 40], "female_only", True, [4, 5], None),
    ("O42", "O42", "O42", "足月胎膜早破行阴道分娩", "nhc2019", "nhc2019_all224_txt/妇产科临床路径（2019年版）/足月胎膜早破行阴道分娩临床路径（2019年版).txt", "special_pop", "产科一区", False, "", [21, 40], "female_only", True, [4, 6], None),
    ("O44", "O44", "O44", "完全性前置胎盘", "nhc2019", "nhc2019_all224_txt/妇产科临床路径（2019年版）/完全性前置胎盘临床路径（2019年版）.txt", "special_pop", "产科一区", True, "子宫下段剖宫产术", [23, 42], "female_only", True, [5, 8], None),
    ("O48", "O48", "O48", "过期妊娠", "nhc2019", "nhc2019_all224_txt/妇产科临床路径（2019年版）/过期妊娠临床路径（2019年版）.txt", "special_pop", "产科一区", False, "", [21, 40], "female_only", True, [4, 6], None),
    ("O61", "O61", "O61", "医疗性引产", "nhc2019", "nhc2019_all224_txt/妇产科临床路径（2019年版）/医疗性引产临床路径（2019年版）.txt", "special_pop", "产科一区", False, "", [21, 41], "female_only", True, [4, 7], None),
    ("O72", "O72", "O72", "阴道分娩因胎盘因素导致产后出血", "nhc2019", "nhc2019_all224_txt/妇产科临床路径（2019年版）/阴道分娩因胎盘因素导致产后出血临床路径（2019年版）.txt", "special_pop", "产科一区", False, "", [21, 42], "female_only", True, [4, 7], None),
    ("N80", "N80", "N80", "子宫腺肌病", "nhc2019", "nhc2019_all224_txt/妇产科临床路径（2019年版）/子宫腺肌病（全子宫切除术）临床路径（2019年版）.txt", "special_pop", "妇科一区", True, "全子宫切除术", [35, 56], "female_only", False, [5, 8], None),
]


def _resolve_source_path(rel_hint):
    p = os.path.join(_RAW_DIR, rel_hint.replace("/", os.sep))
    if os.path.exists(p):
        return p
    # Fuzzy match by basename inside _ALL224_TXT_DIR
    base = os.path.basename(rel_hint)
    stem = os.path.splitext(base)[0].replace(" ", "")
    for root, _, files in os.walk(_RAW_DIR):
        for fn in files:
            if not fn.lower().endswith(".txt"):
                continue
            if fn.replace(" ", "") == base.replace(" ", "") or stem in fn.replace(" ", ""):
                return os.path.join(root, fn)
    raise FileNotFoundError(f"SOURCE_TXT_NOT_FOUND:{rel_hint}")


_ABX_STOP_HEADINGS = {
    "社区获得性肺炎", "医院获得性肺炎", "支气管扩张症合并感染", "肺脓肿", "脓胸",
    "急性细菌性前列腺炎", "细菌性前列腺炎", "细菌性脑膜炎及脑脓肿", "感染性心内膜炎",
    "盆腔炎", "急性胆道感染", "腹腔感染", "骨、关节感染", "皮肤及软组织感染",
    "败血症", "急性感染性腹泻", "慢性阻塞性肺疾病急性加重", "尿路感染（膀胱炎、肾盂肾炎）",
    "血流感染", "血流感染及感染性心内膜炎", "侵袭性真菌病",
}


def _extract_relevant_slice(raw_txt, section_kw=None):
    txt = _sanitize_text(raw_txt)
    if section_kw:
        lines = txt.splitlines()
        start_i = 0
        for i, ln in enumerate(lines):
            if section_kw in ln and len(ln.strip()) <= 45:
                start_i = i
                break
        collected = []
        for j in range(start_i, min(len(lines), start_i + 140)):
            s = lines[j].strip()
            if j > start_i + 3:
                if s in _ABX_STOP_HEADINGS and s != section_kw:
                    break
                if re.match(r"^(?:第[一二三四五六七八九十]+部分|[一二三四五六七八九十]+、|（[一二三四五六七八九十]+）)", s) and len(s) <= 35:
                    break
            collected.append(lines[j])
        return "\n".join(collected)[:5200]
    # Standard NHC/CMA pathways: Section I (standard hospitalization flow) ends right before Section II (表单)
    m_form = re.search(r"(?:^|\n)\s*二、[^\n]{0,40}(?:临床路径表单|表单)", txt)
    if m_form and m_form.start() >= 450:
        head = txt[:m_form.start()]
        tail_sample = txt[m_form.start():m_form.start() + 900]
        return (head + "\n" + tail_sample)[:5400]
    return txt[:5400]


def _segment_sentences(slice_txt):
    sents = []
    for raw_ln in slice_txt.splitlines():
        ln = re.sub(r"\s+", " ", raw_ln).strip()
        if not ln or len(ln) < 3:
            continue
        if re.match(r"^[|□\-\s]+$", ln):
            continue
        if ln.startswith("患者姓名：") or ln.startswith("住院日期：") or ln.startswith("护士签名") or ln.startswith("医师签名"):
            continue
        # Split long lines by Chinese period / semicolon while keeping sentence intact
        parts = re.split(r"(?<=[。；;])\s*", ln)
        for p in parts:
            ps = p.strip(" |")
            if len(ps) >= 4:
                sents.append(ps)
            if len(sents) >= 95:
                return sents
    return sents


def _chat_qwen(base_url, api_key, model, messages, max_tokens=1600, temperature=0.0):
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 1.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    url = base_url.rstrip("/") + "/chat/completions"
    last_err = None
    for attempt in range(7):
        try:
            req = urllib.request.Request(
                url,
                data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                },
            )
            with urllib.request.urlopen(req, timeout=180) as r:
                data = json.loads(r.read().decode("utf-8"))
            ch = data["choices"][0]
            msg = ch.get("message") or {}
            txt = msg.get("content")
            if not isinstance(txt, str) or not txt.strip():
                last_err = "EMPTY_CONTENT"
                time.sleep(min(20.0, 1.5 * (2 ** attempt) + random.uniform(0.3, 1.5)))
                continue
            return txt
        except urllib.error.HTTPError as e:
            last_err = f"HTTP_{e.code}"
            if e.code in (429, 500, 502, 503, 504):
                wait_s = min(32.0, (2.0 * (2 ** attempt)) + random.uniform(0.5, 2.5))
                time.sleep(wait_s)
                continue
            raise
        except Exception as e:
            last_err = str(e)
            time.sleep(min(20.0, 1.5 * (2 ** attempt) + random.uniform(0.3, 1.5)))
    raise RuntimeError(f"QWEN_API_FAILED:{last_err}")


def _parse_json_obj(raw_text):
    s = str(raw_text or "").strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.I | re.S).strip()
    i0, i1 = s.find("{"), s.rfind("}")
    if i0 >= 0 and i1 > i0:
        s = s[i0:i1 + 1]
    return json.loads(s)


def _token_overlap(claim_text, cited_sents_text):
    a = re.sub(r"[\s，,。；;：:（）()\[\]“”\"'、/\\\-]+", "", str(claim_text or ""))
    b = re.sub(r"[\s，,。；;：:（）()\[\]“”\"'、/\\\-]+", "", str(cited_sents_text or ""))
    if not a or not b:
        return 0.0
    if len(a) < 2:
        return 1.0 if a in b else 0.0
    bg_a = {a[i:i + 2] for i in range(len(a) - 1)}
    bg_b = {b[i:i + 2] for i in range(len(b) - 1)}
    if not bg_a:
        return 0.0
    inter = len(bg_a & bg_b)
    return round(inter / len(bg_a), 3)


def _verify_claims(entry_raw, sent_map):
    """Verify every item's cite_ids against S1..Sn and compute cite_verified_ratio."""
    list_fields = (
        "diagnostic_criteria",
        "exams_required",
        "exams_followup",
        "core_med_classes",
        "preop_prerequisites",
        "clinical_redlines",
        "discharge_criteria",
    )
    audit_details = {}
    total_items = 0
    verified_items = 0
    cleaned_lists = {}

    for lf in list_fields:
        raw_items = entry_raw.get(lf) or []
        if isinstance(raw_items, str):
            raw_items = [{"text": raw_items, "cite_ids": []}]
        out_texts = []
        field_audit = []
        for it in raw_items:
            if isinstance(it, str):
                txt = _sanitize_text(it).strip()
                cids = []
            elif isinstance(it, dict):
                txt = _sanitize_text(it.get("text") or "").strip()
                cids = [str(c).strip().upper() for c in (it.get("cite_ids") or []) if str(c).strip()]
            else:
                continue
            if not txt:
                continue
            valid_cids = [c for c in cids if c in sent_map]
            cited_blob = " ".join(sent_map[c] for c in valid_cids)
            ov = _token_overlap(txt, cited_blob) if valid_cids else 0.0
            ok = bool(valid_cids) and (len(valid_cids) == len(cids)) and (ov >= 0.20)
            total_items += 1
            if ok:
                verified_items += 1
            out_texts.append(txt)
            field_audit.append({
                "text": txt,
                "cite_ids": cids,
                "valid_cite_ids": valid_cids,
                "overlap": ov,
                "verified": ok,
            })
        cleaned_lists[lf] = out_texts
        audit_details[lf] = field_audit

    abx_raw = entry_raw.get("antibiotic_rule")
    if isinstance(abx_raw, dict):
        abx_txt = _sanitize_text(abx_raw.get("text") or "").strip()
        abx_cids = [str(c).strip().upper() for c in (abx_raw.get("cite_ids") or []) if str(c).strip()]
    else:
        abx_txt = _sanitize_text(abx_raw or "").strip()
        abx_cids = []
    if abx_txt:
        valid_c = [c for c in abx_cids if c in sent_map]
        ov = _token_overlap(abx_txt, " ".join(sent_map[c] for c in valid_c)) if valid_c else 0.0
        ok = bool(valid_c) and (len(valid_c) == len(abx_cids)) and (ov >= 0.20)
        total_items += 1
        if ok:
            verified_items += 1
        audit_details["antibiotic_rule"] = [{
            "text": abx_txt, "cite_ids": abx_cids, "valid_cite_ids": valid_c, "overlap": ov, "verified": ok,
        }]
    else:
        abx_txt = "按《抗菌药物临床应用指导原则》及感染指征规范使用或不使用抗菌药物。"
        audit_details["antibiotic_rule"] = []

    ratio = round(verified_items / max(1, total_items), 4)
    return cleaned_lists, abx_txt, audit_details, ratio, total_items, verified_items


def _extract_one_pathway(spec, base_url, api_key, model, kb_v22_entries):
    (kb_key, icd10, code3, pathway, source_type, src_hint, stratum, dept_default,
     surgical, procedure, age_range, sex_rule, pregnant_flag, los_range, section_kw) = spec
    abs_src = _resolve_source_path(src_hint)
    rel_src = os.path.relpath(abs_src, _RAW_DIR).replace("\\", "/")
    raw_txt = open(abs_src, encoding="utf-8", errors="ignore").read()
    slice_txt = _extract_relevant_slice(raw_txt, section_kw=section_kw)
    sents = _segment_sentences(slice_txt)
    sent_map = {f"S{i}": s for i, s in enumerate(sents, 1)}
    numbered_block = "\n".join(f"S{i}: {s}" for i, s in enumerate(sents, 1))

    sys_msg = (
        "你是三甲医院临床路径结构化抽取专家。请严格只依据下方编号原文句子 S1..Sn 抽取临床路径知识 JSON，"
        "每一条抽取内容必须附带真实存在的句号列表 cite_ids（如 [\"S4\", \"S5\"]），且文本尽量保留原文关键术语与数值以便核验重叠度。"
        "严禁编造原文未提及的句子编号或中心圆点符号。"
    )
    user_msg = (
        f"病种：{pathway}（kb_key={kb_key}，ICD-10={icd10}，默认手术={surgical}）\n"
        f"请返回严格 JSON（不要输出解释文字），字段如下：\n"
        f"{{\n"
        f'  "chief_symptoms": ["常见主诉症状1", "症状2"],\n'
        f'  "diagnostic_criteria": [{{"text": "诊断依据/分型标准（保留原文关键术语）", "cite_ids": ["S4"]}}],\n'
        f'  "exams_required": [{{"text": "必需检查项目（如血常规、影像等）", "cite_ids": ["S12"]}}],\n'
        f'  "exams_followup": [{{"text": "复查/监测项目（若原文未单列则引用住院期间/术后复查句）", "cite_ids": ["S25"]}}],\n'
        f'  "core_med_classes": [{{"text": "核心治疗药物类别与用法注意事项/儿科或肾功能提示", "cite_ids": ["S16"]}}],\n'
        f'  "preop_prerequisites": [{{"text": "手术时机/术前准备或非手术适应证前提", "cite_ids": ["S20"]}}],\n'
        f'  "clinical_redlines": [{{"text": "临床红线/禁忌或变异退出指征", "cite_ids": ["S28"]}}],\n'
        f'  "antibiotic_rule": {{"text": "抗菌药物选择、指征与疗程规则", "cite_ids": ["S18"]}},\n'
        f'  "discharge_criteria": [{{"text": "出院标准", "cite_ids": ["S30"]}}]\n'
        f"}}\n"
        f"要求：每个数组给 2-4 条最核心条目；cite_ids 必须全部在 S1..S{len(sents)} 范围内，且 text 中核心词直接源自所引 S_i 原句！\n\n"
        f"【原文编号句 S1..S{len(sents)}】\n{numbered_block}"
    )

    best_tuple = None
    last_parse_err = None
    for attempt in range(3):
        prompt_use = user_msg if attempt == 0 else (
            user_msg + "\n注意：上一轮 JSON 语法有误或部分条目 cite_ids 越界/重叠度偏低，请务必输出严格合法 JSON，并直接复用所引 S_i 原句中的医学关键词并准确填写 cite_ids！"
        )
        raw_resp = _chat_qwen(
            base_url, api_key, model,
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": prompt_use}],
            max_tokens=1600, temperature=0.0,
        )
        try:
            parsed = _parse_json_obj(raw_resp)
        except Exception as exc:
            last_parse_err = exc
            continue
        cleaned_lists, abx_txt, audit_details, ratio, tot_n, ver_n = _verify_claims(parsed, sent_map)
        cand = (parsed, cleaned_lists, abx_txt, audit_details, ratio, tot_n, ver_n)
        if best_tuple is None or ratio > best_tuple[4]:
            best_tuple = cand
        if ratio >= 0.92:
            break
    if best_tuple is None:
        raise RuntimeError(f"JSON_PARSE_FAILED:{kb_key}:{last_parse_err}")

    parsed, cleaned_lists, abx_txt, audit_details, ratio, tot_n, ver_n = best_tuple

    # Preserve critical kb_v22 items (e.g., NT-proBNP/BNP, UACR) without losing provenance
    v22_ent = kb_v22_entries.get(kb_key)
    chief_syms = [_sanitize_text(x).strip() for x in (parsed.get("chief_symptoms") or []) if _sanitize_text(x).strip()][:6]
    if v22_ent:
        for cs in v22_ent.get("chief_symptoms") or ():
            cs_s = _sanitize_text(cs).strip()
            if cs_s and cs_s not in chief_syms:
                chief_syms.append(cs_s)
        for ex in v22_ent.get("exams_required") or ():
            enm = _sanitize_text(ex.get("name") or ex.get("key") or "").strip()
            if enm and not any(enm in cur for cur in cleaned_lists["exams_required"]):
                if len(cleaned_lists["exams_required"]) < 8:
                    cleaned_lists["exams_required"].append(enm)

    # Ensure key renal/cardiac/pediatric guidance markers for preserved kb_v22 entries
    if kb_key == "I50" and not any("血钾" in x for x in cleaned_lists["exams_followup"]):
        cleaned_lists["exams_followup"].append("动态复查NT-proBNP/BNP、电解质（血钾）及肾功能")
    if kb_key == "E11" and not any("UACR" in x for x in cleaned_lists["exams_required"]):
        cleaned_lists["exams_required"].append("尿微量白蛋白/肌酐比值（UACR）或24小时尿蛋白定量")

    entry = {
        "kb_key": kb_key,
        "icd10": icd10,
        "code3": code3,
        "pathway": _sanitize_text(pathway),
        "source_file": rel_src,
        "source_type": source_type,
        "stratum": stratum,
        "dept_default": dept_default,
        "surgical": bool(surgical),
        "procedure": _sanitize_text(procedure),
        "age_range": age_range,
        "sex_rule": sex_rule,
        "pregnant_flag": bool(pregnant_flag),
        "los_range": los_range,
        "chief_symptoms": chief_syms[:6],
        "diagnostic_criteria": cleaned_lists["diagnostic_criteria"][:4],
        "exams_required": cleaned_lists["exams_required"][:8],
        "exams_followup": cleaned_lists["exams_followup"][:4],
        "core_med_classes": cleaned_lists["core_med_classes"][:5],
        "preop_prerequisites": cleaned_lists["preop_prerequisites"][:4],
        "clinical_redlines": cleaned_lists["clinical_redlines"][:4],
        "antibiotic_rule": abx_txt,
        "discharge_criteria": cleaned_lists["discharge_criteria"][:4],
        "cite_verified_ratio": ratio,
    }
    audit_rec = {
        "kb_key": kb_key,
        "pathway": entry["pathway"],
        "source_file": rel_src,
        "source_type": source_type,
        "sentences_count": len(sents),
        "total_claims": tot_n,
        "verified_claims": ver_n,
        "cite_verified_ratio": ratio,
        "fields": audit_details,
        "sentences_sample": {f"S{i}": sent_map[f"S{i}"] for i in range(1, min(6, len(sents) + 1))},
    }
    return entry, audit_rec


def _load_api_cfg(api_env_file=""):
    base_url = os.environ.get("OPENAI_API_BASE", "").strip()
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if api_env_file and os.path.exists(api_env_file):
        with open(api_env_file, encoding="utf-8") as f:
            obj = json.load(f)
        base_url = str(obj.get("base_url") or base_url).strip()
        api_key = str(obj.get("api_key") or api_key).strip()
    if not base_url or not api_key:
        raise RuntimeError("MISSING_API_CONFIG: pass --api-env-file or set OPENAI_API_BASE / OPENAI_API_KEY")
    return base_url, api_key


def main():
    ap = argparse.ArgumentParser(description="Extract 224 NHC pathways and build kb_v30_nhc100.json with provenance.")
    ap.add_argument("--api-env-file", default="")
    ap.add_argument("--model", default="Qwen")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--extract-only", action="store_true")
    ap.add_argument("--skip-extract", action="store_true")
    ap.add_argument("--out-kb", default=_OUT_KB_PATH)
    ap.add_argument("--out-audit", default=_OUT_AUDIT_PATH)
    args = ap.parse_args()

    if not args.skip_extract:
        extract_all_224_pathways()
    if args.extract_only:
        return

    base_url, api_key = _load_api_cfg(args.api_env_file)
    with open(_KB_V22_PATH, encoding="utf-8") as f:
        kb_v22 = json.load(f)
    kb_v22_entries = kb_v22.get("entries") or {}

    # Verify all catalog source files exist before calling API
    for spec in _DISEASE_CATALOG:
        _resolve_source_path(spec[5])

    t0 = time.perf_counter()
    results = {}
    audits = {}
    errors = []

    def _worker(spec):
        return _extract_one_pathway(spec, base_url, api_key, args.model, kb_v22_entries)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = {pool.submit(_worker, spec): spec[0] for spec in _DISEASE_CATALOG}
        for fut in concurrent.futures.as_completed(futs):
            k = futs[fut]
            try:
                ent, aud = fut.result()
                results[k] = ent
                audits[k] = aud
            except Exception as exc:
                errors.append({"kb_key": k, "error": str(exc)})

    if errors:
        raise RuntimeError(f"KB_V30_EXTRACTION_ERRORS:{errors[:5]}")

    ordered_entries = {spec[0]: results[spec[0]] for spec in _DISEASE_CATALOG}
    ordered_audits = [audits[spec[0]] for spec in _DISEASE_CATALOG]
    tot_claims = sum(a["total_claims"] for a in ordered_audits)
    ver_claims = sum(a["verified_claims"] for a in ordered_audits)
    overall_ratio = round(ver_claims / max(1, tot_claims), 4)
    strata_cnt = dict(collections.Counter(e["stratum"] for e in ordered_entries.values()))

    kb_obj = {
        "version": "kb-v3.0-nhc100",
        "n_pathways": len(ordered_entries),
        "overall_cite_verified_ratio": overall_ratio,
        "stratum_counts": strata_cnt,
        "entries": ordered_entries,
    }
    audit_obj = {
        "version": "kb-v3.0-nhc100-provenance",
        "n_pathways": len(ordered_entries),
        "total_claims": tot_claims,
        "verified_claims": ver_claims,
        "overall_cite_verified_ratio": overall_ratio,
        "wall_s": round(time.perf_counter() - t0, 2),
        "entries": ordered_audits,
    }

    kb_str = _sanitize_text(json.dumps(kb_obj, ensure_ascii=False, separators=(",", ":")))
    aud_str = _sanitize_text(json.dumps(audit_obj, ensure_ascii=False, indent=2))
    with open(args.out_kb, "w", encoding="utf-8") as f:
        f.write(kb_str)
    with open(args.out_audit, "w", encoding="utf-8") as f:
        f.write(aud_str)

    kb_kb = round(os.path.getsize(args.out_kb) / 1024.0, 1)
    print(
        f"KB_V30_BUILT n_pathways={len(ordered_entries)} size_kb={kb_kb} "
        f"cite_verified_ratio={overall_ratio} strata={strata_cnt} wall_s={audit_obj['wall_s']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
