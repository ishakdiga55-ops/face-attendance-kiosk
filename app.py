import csv
import io
import json
import os
import time
from datetime import datetime

import cv2
import numpy as np
import streamlit as st
import yaml

from src.face_recognizer import FaceRecognizer

st.set_page_config(page_title="جهاز بصمة الوجه - حضور وانصراف", layout="centered")
st.title("🕒 جهاز الحضور والانصراف بالتعرف على الوجه")

with open("config.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

@st.cache_resource(show_spinner="⏳ تحميل نظام التعرف على الوجه...")
def get_face():
    return FaceRecognizer(config)

face_rec = get_face()
LOG_PATH = "attendance_kiosk.json"

def load_logs():
    if os.path.exists(LOG_PATH):
        try:
            with open(LOG_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def save_logs(data):
    with open(LOG_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

today = datetime.now().strftime("%Y-%m-%d")
logs = load_logs()
logs.setdefault(today, {})

tab_kiosk, tab_enroll, tab_records = st.tabs(
    ["📷 جهاز الحضور والانصراف", "➕ تسجيل موظف جديد", "📋 سجل اليوم"]
)

# 1) جهاز الحضور والانصراف
with tab_kiosk:
    st.subheader("قف أمام الكاميرا وسجّل حضورك أو انصرافك")
    mode = st.radio(
        "نوع العملية:",
        ["⚡ تلقائي (أول مسح حضور، ثاني مسح انصراف)", "🟢 تسجيل حضور فقط", "🟠 تسجيل انصراف فقط"],
        horizontal=True,
    )

    photo = st.camera_input("📸 اضغط لالتقاط صورة وجهك")
    if photo is not None:
        arr = np.asarray(bytearray(photo.read()), dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        res = face_rec.recognize(img)

        if not res or not res["known"]:
            st.error("❌ الوجه غير مسجل أو غير واضح. سجّل الموظف أولاً من تبويب (تسجيل موظف جديد).")
        else:
            name = res["name"]
            role = res["role"]
            rec = logs[today].get(name, {"name": name, "role": role, "check_in": None, "check_out": None})
            rec["role"] = role
            now_str = datetime.now().strftime("%H:%M:%S")

            if mode.startswith("⚡") or mode.startswith("🟢"):
                if rec.get("check_in"):
                    st.warning(f"ℹ️ {name} سجّل الحضور مسبقاً اليوم الساعة {rec['check_in']}")
                else:
                    rec["check_in"] = now_str
                    st.success(f"🟢 مرحباً {name} — تم تسجيل الحضور (Check-In) الساعة {now_str}")
            elif mode.startswith("🟠"):
                if not rec.get("check_in"):
                    st.error(f"⚠️ {name} لم يسجل الحضور بعد اليوم.")
                elif rec.get("check_out"):
                    st.warning(f"ℹ️ {name} سجّل الانصراف مسبقاً الساعة {rec['check_out']}")
                else:
                    rec["check_out"] = now_str
                    st.info(f"🟠 مع السلامة {name} — تم تسجيل الانصراف الساعة {now_str}")

            logs[today][name] = rec
            save_logs(logs)

# 2) تسجيل موظف جديد
with tab_enroll:
    st.subheader("تسجيل وجه موظف مرة واحدة")
    name = st.text_input("اسم الموظف")
    role = st.text_input("الوظيفة / القسم", value="موظف")
    enroll_img = st.camera_input("التقط صورة واضحة للوجه للتسجيل")

    if enroll_img is not None and st.button("💾 حفظ بصمة الوجه"):
        if not name.strip():
            st.warning("اكتب اسم الموظف أولاً.")
        else:
            arr = np.asarray(bytearray(enroll_img.read()), dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            ok, msg = face_rec.enroll(name, role, img)
            if ok:
                st.success(msg)
            else:
                st.error(msg)

    st.markdown("### 👥 الموظفون المسجلون")
    people = face_rec.list_people()
    if people:
        st.dataframe(people, use_container_width=True, hide_index=True)
        del_name = st.selectbox("حذف موظف:", ["-"] + [p["الاسم"] for p in people])
        if del_name != "-" and st.button("🗑️ حذف"):
            face_rec.delete_person(del_name)
            st.success(f"تم حذف {del_name}")
            st.rerun()
    else:
        st.info("لا يوجد موظفون بعد.")

# 3) سجل اليوم
with tab_records:
    st.subheader(f"📋 سجل يوم {today}")
    rows = []
    for name, rec in logs[today].items():
        rows.append({
            "الموظف": name,
            "الوظيفة": rec.get("role", ""),
            "الحضور": rec.get("check_in") or "-",
            "الانصراف": rec.get("check_out") or "-",
            "الحالة": "انصرف" if rec.get("check_out") else ("حاضر" if rec.get("check_in") else "غائب"),
        })

    if rows:
        st.dataframe(rows, use_container_width=True, hide_index=True)
    else:
        st.info("لا توجد سجلات اليوم.")

    buf = io.StringIO()
    buf.write("\ufeff")
    w = csv.writer(buf)
    w.writerow(["التاريخ", "الموظف", "الوظيفة", "الحضور", "الانصراف", "الحالة"])
    for r in rows:
        w.writerow([today, r["الموظف"], r["الوظيفة"], r["الحضور"], r["الانصراف"], r["الحالة"]])

    st.download_button(
        "⬇️ تصدير CSV / Excel",
        data=buf.getvalue().encode("utf-8-sig"),
        file_name=f"attendance_{today}.csv",
        mime="text/csv",
    )