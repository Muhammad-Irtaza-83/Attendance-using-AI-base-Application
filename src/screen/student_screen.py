import time

import numpy as np
from PIL import Image, ImageOps
import streamlit as st

from src.ui.base_layout import style_background_dashbord, style_base_layout
from src.components.header import header_dashboard
from src.components.footer import footer_dachboard
from src.pipelines.face_pipeline import predict_attendance, get_face_embaddings, train_classifier
from src.pipelines.voice_pipeline import get_voice_embadding
from src.database.db import (
    get_all_students,
    create_student,
    get_student_subjects,
    get_student_attendance,
    unenroll_student_to_subject,
)
from src.components.dialog_enroll import enroll_dialog
from src.components.subject_card import subject_card


def _load_rgb_array(uploaded_file):
    uploaded_file.seek(0)
    img = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
    return np.array(img, dtype=np.uint8)


def student_dachbord():
    student_data = st.session_state.student_data
    student_id = student_data["student_id"]
    c1, c2 = st.columns(2, vertical_alignment="center", gap="xxlarge")
    with c1:
        header_dashboard()

    with c2:
        st.subheader(f"""Welcome back {student_data["name"]}""")
        if st.button("Logout", type="secondary", key="loginbackbtn", shortcut="control+backspace"):
            st.session_state["is_logged_in"] = False
            del st.session_state.student_data
            st.rerun()

    st.space()

    col1, col2 = st.columns(2)
    with col1:
        st.header("Your Enrolled Subjects")

    with col2:
        if st.button("Enroll in Subject", type="primary", width="stretch"):
            enroll_dialog()

    st.divider()

    with st.spinner("Loading your enrolled subjects..."):
        subjects = get_student_subjects(student_id)
        logs = get_student_attendance(student_id)

    stats_map = {}

    for log in logs:
        sid = log["subject_id"]

        if sid not in stats_map:
            stats_map[sid] = {"total": 0, "attended": 0}
        stats_map[sid]["total"] += 1

        if log.get("is_present"):
            stats_map[sid]["attended"] += 1

    if not subjects:
        st.info("You are not enrolled in any subjects yet.")

    cols = st.columns(2)
    for i, sub_nods in enumerate(subjects):
        sub = sub_nods["subjects"]
        sid = sub["subject_id"]

        stats = stats_map.get(sid, {"total": 0, "attended": 0})

        def unenroll_btn(curr_student_id=student_id, curr_sid=sid, curr_name=sub["name"], idx=i):
            if st.button(
                "Unenroll from this course",
                key=f"unenroll_{curr_sid}_{idx}",
                type="tertiary",
                icon=":material/delete_forever:",
            ):
                unenroll_student_to_subject(curr_student_id, curr_sid)
                st.toast(f"Unenrolled from {curr_name} successfully")
                st.rerun()

        with cols[i % 2]:
            subject_card(
                name=sub["name"],
                code=sub["subject_code"],
                section=sub["section"],
                stats=[
                    ("📅", "Total", stats["total"]),
                    ("✅", "Attended", stats["attended"]),
                ],
                footer_callback=unenroll_btn,
            )

    footer_dachboard()


def student_screen():
    style_background_dashbord()
    style_base_layout()

    if "student_data" in st.session_state:
        student_dachbord()
        return

    c1, c2 = st.columns(2, vertical_alignment="center", gap="xxlarge")
    with c1:
        header_dashboard()

    with c2:
        if st.button("Go back home", type="secondary", key="loginbackbtn", shortcut="control+backspace"):
            st.session_state["login_type"] = None
            st.rerun()

    st.header("Login using FaceId", text_alignment="center")

    st.space()
    show_register = False
    photo_source = st.camera_input("Position your face in center")

    if photo_source:
        img = _load_rgb_array(photo_source)
        with st.spinner("AI is scanning your face..."):
            detected, all_ids, num_faces = predict_attendance(img)

            if num_faces == 0:
                st.warning("Not detected any face, please try again.")
            elif num_faces > 1:
                st.warning("Multiple faces detected, please try again.")
            else:
                if detected:
                    student_id = list(detected.keys())[0]
                    all_students = get_all_students()
                    student = next((s for s in all_students if s["student_id"] == student_id), None)

                    if student:
                        st.session_state.is_logged_in = True
                        st.session_state.user_role = "student"
                        st.session_state.student_data = student
                        st.toast(f"Welcome back {student['name']}")
                        time.sleep(1)
                        st.rerun()
                    else:
                        train_classifier()
                        st.info("Face profile not found in database. Please register below.")
                        show_register = True
                else:
                    if not all_ids:
                        st.info("No students are registered yet. Please create an account below.")
                    else:
                        st.info("Face not recognized, you may be a new student.")
                    show_register = True

    if show_register:
        with st.container(border=True):
            st.header("Register as new student")
            name = st.text_input("Enter your name", placeholder="Alice")

            st.subheader('Optional : Voice Enrollment')
            st.info("Enroll your voice for voice-only attendance")

            audio_data = None
            try:
                audio_data = st.audio_input('Record a short phrase like I am present, My name is Akash.')
            except Exception:
                st.error('Audio Data failed!')

            if st.button("Create Account", type="primary"):
                if name:
                    with st.spinner("Creating your account..."):
                        img = _load_rgb_array(photo_source)
                        encodings = get_face_embaddings(img)

                        if encodings:
                            face_emb = encodings[0].tolist()

                            voice_emb = None
                            if audio_data:
                                audio_data.seek(0)
                                voice_emb = get_voice_embadding(audio_data.read())

                            response_data = create_student(name, face_embedding=face_emb, voice_embedding=voice_emb)

                            if response_data:
                                train_classifier()
                                st.session_state.is_logged_in = True
                                st.session_state.user_role = "student"
                                st.session_state.student_data = response_data[0]
                                st.toast(f"Profile created Hi {response_data[0]['name']}")
                                time.sleep(1)
                                st.rerun()
                            else:
                                st.error("Couldn't save your profile for registration. Please try again.")
                        else:
                            st.error("Couldn't capture your face for registration. Please try again.")
                else:
                    st.error("Please enter your name to create account")

    footer_dachboard()
