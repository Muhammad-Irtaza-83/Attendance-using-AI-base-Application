import streamlit as st

from src.database.db import create_attendance


def show_attendance_result(df, logs, face_summary=None, annotated_images=None):
    st.write('Please review attendance before confirming.')

    if face_summary:
        m1, m2, m3 = st.columns(3)
        m1.metric("Faces Detected", face_summary.get("total_faces", 0))
        m2.metric("Recognized", face_summary.get("matched_faces", 0))
        m3.metric("Unknown", face_summary.get("unknown_faces", 0))

    if annotated_images:
        with st.expander("Face Analysis Preview", expanded=True):
            cols = st.columns(min(2, len(annotated_images)))
            for idx, (caption, img) in enumerate(annotated_images):
                with cols[idx % len(cols)]:
                    st.image(img, caption=caption, width='stretch')

    st.dataframe(df, hide_index=True, width='stretch')

    col1, col2 = st.columns(2)

    with col1:
        if st.button('Discard', width='stretch'):
            st.session_state.voice_attendance_results = None
            st.session_state.attendance_images = []
            st.rerun()

    with col2:
        if st.button('Confirm & Save', width='stretch', type='primary'):
            try:
                create_attendance(logs)
                st.toast("Attendance taken")
                st.session_state.attendance_images = []
                st.session_state.voice_attendance_results = None
                st.rerun()
            except Exception as e:
                st.error(f'Sync failed: {e}')


@st.dialog("Attendance Reports", width="large")
def attendance_result_dialog(df, logs, face_summary=None, annotated_images=None):
    show_attendance_result(df, logs, face_summary=face_summary, annotated_images=annotated_images)
