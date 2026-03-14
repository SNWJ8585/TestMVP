import os
import time
from datetime import datetime
from typing import Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from config_manager import define_rois
from database import (
    get_anomalies,
    get_frame_range,
    get_heatmap_by_frame_window,
    get_heatmap_data,
    get_snapshot_by_frame,
    get_today_flow_by_time,
    init_db,
)
from log_manager import LogManager
from pipeline import FullChainPipeline
from processor import FrameQueue, Processor

# 页面配置
st.set_page_config(
    page_title="Museum-Flow-AI",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# 加载自定义 CSS
def load_css():
    css_path = os.path.join("assets", "style.css")
    if os.path.exists(css_path):
        with open(css_path, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


load_css()

# 初始化数据库
init_db()

# 初始化 session state
if "processor" not in st.session_state:
    st.session_state.processor = None
    st.session_state.pipeline = None
    st.session_state.frame_queue = FrameQueue()
    st.session_state.mode = "展示模式"
    st.session_state.log_manager = LogManager()
    st.session_state.is_running = False
    st.session_state.last_frame_time = None
    st.session_state.last_frame_id = None
    st.session_state.analysis_done = False
    st.session_state.video_meta = None


def run_roi_config(video_path: str, config_path: str = "config.json"):
    define_rois(video_path=video_path, config_path=config_path)


def get_video_meta(video_path: str) -> Optional[Tuple[float, int, float]]:
    if not os.path.exists(video_path):
        return None
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    duration = frame_count / fps if fps > 0 else 0.0
    return fps, frame_count, duration


def read_frame_at(video_path: str, frame_idx: int) -> Optional[np.ndarray]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    return frame


def render_status_chips(lines):
    chips = "".join([f"<span class='chip'>{line}</span>" for line in lines])
    st.markdown(f"<div class='chip-row'>{chips}</div>", unsafe_allow_html=True)


def render_section_title(title: str, icon_svg: str):
    st.markdown(
        f"""
        <div class="section-title">
          <span class="section-icon">{icon_svg}</span>
          <span class="section-text">{title}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    st.markdown(
        """
        <div class="doc-header">
          <div class="doc-title">馆内实时人流监控</div>
        </div>
        <div class="section-divider"></div>
        """,
        unsafe_allow_html=True,
    )

    # 侧边栏：模式选择和基础配置
    st.sidebar.header("系统设置")
    mode = st.sidebar.radio(
        "运行模式",
        ["展示模式", "调试模式", "智慧展馆全链路"],
        index=0,
        help="智慧展馆全链路：Stage 1–4 流水线 + Pydantic 校验 + 访客标签",
    )

    st.sidebar.markdown("---")
    st.sidebar.header("基础配置")
    video_path = st.sidebar.text_input("视频路径 / 摄像头索引", value="sample.mp4")
    model_path = st.sidebar.text_input("YOLO 模型路径", value="yolov8n.pt")

    if st.sidebar.button("定义/编辑观测区域 (ROI)"):
        if not os.path.exists(video_path) and not video_path.isdigit():
            st.error("视频路径不存在，请检查。")
        else:
            if video_path.isdigit():
                st.warning("当前 ROI 工具仅支持本地视频文件，请先录制一段短视频用于标注。")
            else:
                st.info("已在桌面弹出 OpenCV 窗口，请在窗口中拖拽矩形区域，按 S 保存并退出。")
                run_roi_config(video_path)

    # 调试模式：参数调节面板
    if mode == "调试模式":
        st.sidebar.markdown("---")
        st.sidebar.header("调试参数")
        confidence = st.sidebar.slider("YOLO 置信度", 0.1, 0.9, 0.25, 0.05)
        dbscan_eps = st.sidebar.slider("DBSCAN 邻域半径 (eps)", 10.0, 200.0, 50.0, 5.0)
        dbscan_min_samples = st.sidebar.slider("DBSCAN 最小人数 (MinPts)", 2, 10, 3, 1)
        min_dwell_time = st.sidebar.slider("最小停留时间 (秒)", 0.0, 300.0, 0.0, 5.0)
    else:
        confidence = 0.25
        dbscan_eps = 50.0
        dbscan_min_samples = 3
        min_dwell_time = 0.0

    st.sidebar.markdown("---")
    st.sidebar.header("检测控制")

    # 主界面布局
    col_left, col_spacer, col_right = st.columns([2, 0.14, 1])

    with col_left:
        render_section_title(
            "视频画面",
            """
            <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true">
              <rect x="3" y="6" width="18" height="12" fill="none" stroke="#111" stroke-width="1.5"/>
              <circle cx="8" cy="12" r="2" fill="none" stroke="#111" stroke-width="1.5"/>
              <path d="M13 10l4 2-4 2z" fill="#111"/>
            </svg>
            """,
        )
        frame_placeholder = st.empty()
        progress_placeholder = st.empty()
        timeline_container = st.container()

    with col_spacer:
        st.markdown("&nbsp;", unsafe_allow_html=True)

    with col_right:
        render_section_title(
            "实时数据面板",
            """
            <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true">
              <path d="M4 19V5h2v14zm7 0V9h2v10zm7 0v-6h2v6z" fill="#111"/>
            </svg>
            """,
        )
        total_people_placeholder = st.metric("当前馆内总人数", 0)
        roi_text_placeholder = st.empty()
        avg_dwell_placeholder = st.empty()

        st.markdown("---")
        render_section_title(
            "运行状态",
            """
            <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true">
              <circle cx="12" cy="12" r="8" fill="none" stroke="#111" stroke-width="1.5"/>
              <path d="M12 7v6l4 2" stroke="#111" stroke-width="1.5" fill="none"/>
            </svg>
            """,
        )
        status_lines = []
        status_lines.append(f"运行中: {'是' if st.session_state.is_running else '否'}")
        if st.session_state.processor is not None:
            status_lines.append(f"处理线程: {'存活' if st.session_state.processor.is_alive() else '已停止'}")
            if getattr(st.session_state.processor, "last_error", None):
                status_lines.append(f"错误: {st.session_state.processor.last_error}")
        if st.session_state.pipeline is not None:
            status_lines.append(f"全链路线程: {'存活' if st.session_state.pipeline.is_alive() else '已停止'}")
            if getattr(st.session_state.pipeline, "last_error", None):
                status_lines.append(f"错误: {st.session_state.pipeline.last_error}")
        last_ts = st.session_state.last_frame_time
        if last_ts:
            age = time.time() - last_ts
            status_lines.append(f"最近帧: {age:.1f} 秒前")
        else:
            status_lines.append("最近帧: 尚未收到")
        render_status_chips(status_lines)

        st.markdown("---")
        render_section_title(
            "异常报警",
            """
            <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true">
              <path d="M12 4l8 14H4z" fill="none" stroke="#111" stroke-width="1.5"/>
              <path d="M12 9v5" stroke="#111" stroke-width="1.5"/>
              <circle cx="12" cy="17" r="1" fill="#111"/>
            </svg>
            """,
        )
        anomaly_placeholder = st.empty()

        st.markdown("---")
        render_section_title(
            "数据导出",
            """
            <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true">
              <path d="M12 4v9" stroke="#111" stroke-width="1.5"/>
              <path d="M8 9l4 4 4-4" fill="none" stroke="#111" stroke-width="1.5"/>
              <rect x="5" y="17" width="14" height="3" fill="none" stroke="#111" stroke-width="1.5"/>
            </svg>
            """,
        )
        export_col1, export_col2 = st.columns([2, 1])
        with export_col1:
            if st.button("导出当前检测报告", use_container_width=True):
                if st.session_state.log_manager and st.session_state.log_manager.session_data:
                    try:
                        json_path, csv_path = st.session_state.log_manager.export_session()
                        st.success("报告已导出")
                        st.info(f"JSON: `{json_path}`\n\nCSV: `{csv_path}`")

                        with open(json_path, "rb") as f:
                            st.download_button(
                                "下载 JSON",
                                f.read(),
                                file_name=os.path.basename(json_path),
                                mime="application/json",
                            )
                        with open(csv_path, "rb") as f:
                            st.download_button(
                                "下载 CSV",
                                f.read(),
                                file_name=os.path.basename(csv_path),
                                mime="text/csv",
                            )
                    except Exception as e:
                        st.error(f"导出失败: {e}")
                else:
                    st.warning("当前没有检测数据可导出，请先启动检测。")
            st.markdown("<span class='pill pill-muted'>导出当前报告</span>", unsafe_allow_html=True)

        # 显示会话统计
        if st.session_state.log_manager:
            summary = st.session_state.log_manager.get_session_summary()
            if summary["total_records"] > 0:
                st.markdown("---")
                render_section_title(
                    "会话统计",
                    """
                    <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true">
                      <path d="M4 17h16" stroke="#111" stroke-width="1.5"/>
                      <path d="M6 17V7h4v10zm6 0V5h4v12z" fill="#111"/>
                    </svg>
                    """,
                )
                st.metric("总记录数", summary["total_records"])
                st.metric("唯一访客数", summary["unique_visitors"])
                st.metric("检测区域数", len(summary["unique_areas"]))
                st.metric("聚类事件数", summary["total_clusters"])

    st.markdown("---")

    # 底部：历史趋势图和热力图
    col_chart1, col_chart2 = st.columns(2)

    with col_chart1:
        render_section_title(
            "历史趋势图（当日人流曲线）",
            """
            <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true">
              <path d="M4 18h16" stroke="#111" stroke-width="1.5"/>
              <path d="M6 15l4-4 4 3 4-6" fill="none" stroke="#111" stroke-width="1.5"/>
            </svg>
            """,
        )
        chart_placeholder = st.empty()

    with col_chart2:
        render_section_title(
            "热力图（过去 5 分钟）",
            """
            <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true">
              <circle cx="8" cy="12" r="3" fill="none" stroke="#111" stroke-width="1.5"/>
              <circle cx="16" cy="12" r="5" fill="none" stroke="#111" stroke-width="1.5"/>
            </svg>
            """,
        )
        heatmap_placeholder = st.empty()

    # 启动/停止检测
    start = st.sidebar.button("启动检测")
    stop = st.sidebar.button("停止检测")

    st.sidebar.markdown("<div class='pill-group'>", unsafe_allow_html=True)
    st.sidebar.markdown(
        f"<span class='pill {'pill-active' if st.session_state.is_running else ''}'><span class='pill-icon'>●</span>启动检测</span>",
        unsafe_allow_html=True,
    )
    st.sidebar.markdown(
        "<span class='pill'><span class='pill-icon'>■</span>停止检测</span>",
        unsafe_allow_html=True,
    )
    st.sidebar.markdown("</div>", unsafe_allow_html=True)

    if start and st.session_state.processor is None and st.session_state.pipeline is None:
        st.session_state.last_frame_time = None
        st.session_state.last_frame_id = None
        st.session_state.analysis_done = False
        st.session_state.video_meta = get_video_meta(video_path)
        if not os.path.exists(video_path) and not video_path.isdigit():
            st.error("视频路径不存在或摄像头索引非法。")
        else:
            if mode == "智慧展馆全链路":
                st.session_state.pipeline = FullChainPipeline(
                    video_path=video_path,
                    frame_queue=st.session_state.frame_queue,
                    config_path="config.json",
                    model_path=model_path if os.path.exists(model_path) else "yolov8n.pt",
                    confidence=confidence,
                    dbscan_eps=dbscan_eps,
                    dbscan_min_samples=dbscan_min_samples,
                )
                st.session_state.pipeline.start()
                st.success("全链路已启动（Stage 1–4 + 访客标签）")
                st.session_state.is_running = True
            else:
                st.session_state.log_manager.start_session()
                if mode == "调试模式":
                    st.session_state.processor = Processor(
                        video_path=video_path,
                        frame_queue=st.session_state.frame_queue,
                        model_path=model_path if os.path.exists(model_path) else "yolov8n.pt",
                        confidence=confidence,
                        dbscan_eps=dbscan_eps,
                        dbscan_min_samples=dbscan_min_samples,
                        min_dwell_time=min_dwell_time,
                        log_manager=st.session_state.log_manager,
                    )
                else:
                    st.session_state.processor = Processor(
                        video_path=video_path,
                        frame_queue=st.session_state.frame_queue,
                        model_path=model_path if os.path.exists(model_path) else "yolov8n.pt",
                        log_manager=st.session_state.log_manager,
                    )
                st.session_state.processor.start()
                st.success("检测已启动")
                st.session_state.is_running = True

    if stop and (st.session_state.processor is not None or st.session_state.pipeline is not None):
        if st.session_state.pipeline is not None:
            st.session_state.pipeline.stop()
            st.session_state.pipeline = None
        if st.session_state.processor is not None:
            st.session_state.processor.stop()
            import time as _time

            _time.sleep(0.5)
            if st.session_state.log_manager and st.session_state.log_manager.session_data:
                try:
                    json_path, csv_path = st.session_state.log_manager.export_session()
                    st.success("检测已停止，日志已自动导出")
                    st.info(f"JSON: `{json_path}`\n\nCSV: `{csv_path}`")
                except Exception as e:
                    st.warning(f"日志导出失败: {e}")
            st.session_state.processor = None
        st.info("检测已停止")
        st.session_state.is_running = False

    # 如果线程结束，标记分析完成
    if st.session_state.is_running:
        if st.session_state.processor is not None and not st.session_state.processor.is_alive():
            st.session_state.is_running = False
            st.session_state.analysis_done = True
        if st.session_state.pipeline is not None and not st.session_state.pipeline.is_alive():
            st.session_state.is_running = False
            st.session_state.analysis_done = True

    # 主循环：不断从队列拿最新帧并渲染
    latest_frame: Optional[np.ndarray] = None
    latest_info = None

    frame_data = st.session_state.frame_queue.get_latest()
    if frame_data is not None:
        latest_frame, latest_info = frame_data
        st.session_state.last_frame_time = time.time()

    # 进度条（放在视频下方）
    if st.session_state.video_meta and st.session_state.last_frame_id is not None:
        _, frame_count, _ = st.session_state.video_meta
        if frame_count > 0:
            progress_value = min(max(st.session_state.last_frame_id / frame_count, 0.0), 1.0)
            progress_placeholder.progress(progress_value)
        else:
            progress_placeholder.empty()
    else:
        progress_placeholder.empty()

    # 回放：分析完成后，时间轴在视频下方
    if st.session_state.analysis_done and st.session_state.video_meta:
        fps, frame_count, duration = st.session_state.video_meta
        with timeline_container:
            render_section_title(
                "时间轴回放",
                """
                <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true">
                  <circle cx="12" cy="12" r="7" fill="none" stroke="#111" stroke-width="1.5"/>
                  <path d="M12 8v5l3 2" stroke="#111" stroke-width="1.5" fill="none"/>
                </svg>
                """,
            )
            slider_sec = st.slider("时间位置 (秒)", 0.0, float(duration), 0.0, 0.1)
        frame_idx = min(int(slider_sec * fps), max(frame_count - 1, 0))
        frame = read_frame_at(video_path, frame_idx)
        if frame is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(rgb, channels="RGB", use_column_width=True)
        snapshot = get_snapshot_by_frame(frame_idx)
        if snapshot:
            total_people_placeholder.metric("当前馆内总人数", snapshot["total_people"])
            lines = []
            for roi_id, cnt in snapshot["roi_counts"].items():
                lines.append(f"区域 {roi_id}: {cnt} 人")
            roi_text_placeholder.markdown("  \n".join(lines) if lines else "暂无区域数据")
        heatmap_data = get_heatmap_by_frame_window(frame_idx, window=30)
        if heatmap_data:
            df_heat = pd.DataFrame(heatmap_data, columns=["x", "y", "roi_id"])
            fig_heat = px.density_heatmap(
                df_heat,
                x="x",
                y="y",
                nbinsx=30,
                nbinsy=30,
                title="人流密度热力图",
                color_continuous_scale="Greys",
            )
            fig_heat.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#1d1b20",
            )
            heatmap_placeholder.plotly_chart(fig_heat, use_container_width=True)
        else:
            heatmap_placeholder.write("暂无热力图数据")
    else:
        # 实时显示
        if latest_frame is not None:
            rgb = cv2.cvtColor(latest_frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(rgb, channels="RGB", use_column_width=True)

        if latest_info is not None:
            st.session_state.last_frame_id = latest_info.get("frame_id")
            total_people = latest_info.get("total_people", 0)
            total_people_placeholder.metric("当前馆内总人数", total_people)

            roi_counts = latest_info.get("roi_counts", {})
            roi_avg_dwell = latest_info.get("roi_avg_dwell", {})
            lines = []
            for roi_id, cnt in roi_counts.items():
                avg_dwell = roi_avg_dwell.get(roi_id, 0.0)
                lines.append(f"区域 {roi_id}: {cnt} 人 | 平均停留: {avg_dwell:.1f} 秒")
            visitor_labels = latest_info.get("visitor_labels", {})
            if visitor_labels:
                lines.append("访客标签（Stage 4）")
                for tid, label in list(visitor_labels.items())[:10]:
                    lines.append(f"- ID {tid}: {label}")
            if lines:
                roi_text_placeholder.markdown("  \n".join(lines))
            else:
                roi_text_placeholder.markdown("暂无区域数据")

            # 异常报警
            if mode == "展示模式":
                long_stays, clusters = get_anomalies(min_dwell_time, dbscan_min_samples)
                anomaly_text = []
                if long_stays:
                    anomaly_text.append("停留超时:")
                    for stay in long_stays[:5]:
                        person_id, roi_id, enter_time, leave_time, total_time, x, y = stay
                        anomaly_text.append(
                            f"  - ID {person_id} 在区域 {roi_id} 停留 {total_time:.1f} 秒 (坐标: {x:.0f}, {y:.0f})"
                        )
                if clusters:
                    anomaly_text.append("高密度聚集:")
                    for cluster in clusters[:5]:
                        cluster_id, cnt, avg_x, avg_y, last_ts = cluster
                        anomaly_text.append(
                            f"  - 聚类 {cluster_id}: {cnt} 人 (坐标: {avg_x:.0f}, {avg_y:.0f})"
                        )
                if anomaly_text:
                    anomaly_placeholder.markdown("  \n".join(anomaly_text))
                else:
                    anomaly_placeholder.markdown("无异常")

        # 历史趋势图
        times, counts = get_today_flow_by_time()
        if times:
            df_flow = pd.DataFrame({"时间": times, "人数": counts})
            fig_flow = px.line(df_flow, x="时间", y="人数", title="当日人流变化")
            fig_flow.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#1d1b20",
            )
            chart_placeholder.plotly_chart(fig_flow, use_container_width=True)
        else:
            chart_placeholder.write("暂无今日历史数据")

        # 热力图
        heatmap_data = get_heatmap_data(minutes=5)
        if heatmap_data:
            df_heat = pd.DataFrame(heatmap_data, columns=["x", "y", "roi_id"])
            fig_heat = px.density_heatmap(
                df_heat,
                x="x",
                y="y",
                nbinsx=30,
                nbinsy=30,
                title="人流密度热力图",
                color_continuous_scale="Greys",
            )
            fig_heat.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#1d1b20",
            )
            heatmap_placeholder.plotly_chart(fig_heat, use_container_width=True)
        else:
            heatmap_placeholder.write("暂无热力图数据（需运行检测）")

    # 自动刷新，确保视频与统计实时更新
    if st.session_state.get("is_running"):
        time.sleep(0.2)
        st.rerun()


if __name__ == "__main__":
    main()
