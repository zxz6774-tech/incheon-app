import streamlit as st
import pandas as pd
import joblib
import folium
import h3
from streamlit_folium import st_folium
from openai import OpenAI

# ------------------------------------------------------
# 1. 페이지 설정 및 스타일
# ------------------------------------------------------
st.set_page_config(page_title="송도 H3 육각형 상권 분석", page_icon="⬢", layout="wide")

st.markdown("""
    <style>
    .stApp { background-color: #0E1117; color: #FAFAFA; }
    h1 { color: #00D4FF; } 
    div.stMetric { background-color: #1E1E1E; border: 1px solid #333; border-radius: 10px; padding: 10px; }
    div.stAlert { border-radius: 10px; }
    </style>
    """, unsafe_allow_html=True)

# ------------------------------------------------------
# 2. H3 버전 호환성 처리 함수 (v3 vs v4)
# ------------------------------------------------------
def get_h3_hex(lat, lng, res):
    try:
        # H3 버전 4.x (최신)
        return h3.latlng_to_cell(lat, lng, res)
    except AttributeError:
        # H3 버전 3.x (구버전)
        return h3.geo_to_h3(lat, lng, res)

def get_h3_boundary(h3_index):
    try:
        # H3 버전 4.x (최신)
        return h3.cell_to_boundary(h3_index)
    except AttributeError:
        # H3 버전 3.x (구버전)
        return h3.h3_to_geo_boundary(h3_index)

# ------------------------------------------------------
# 3. 데이터 로드 및 처리
# ------------------------------------------------------
@st.cache_resource
def load_data_and_process():
    try:
        # 1. 데이터 파일 확인
        df = pd.read_csv("data/commercial_data_v2.csv")
        
        # 송도 데이터만 필터링
        df = df[df['지역'].str.contains('송도')]
        
        # 2. 모델 파일 확인
        model = joblib.load("models/xgboost_best.pkl")
        le = joblib.load("models/region_encoder.pkl")
        
        # 3. H3 변환 (에러 발생 시점 확인용)
        # 해상도 9: 약 한 블럭 크기
        df['h3_index'] = df.apply(lambda x: get_h3_hex(x['위도'], x['경도'], 9), axis=1)
        
        return df, model, le, None  # 성공 시 에러 없음
        
    except FileNotFoundError as e:
        return None, None, None, f"파일을 찾을 수 없습니다: {e}"
    except Exception as e:
        return None, None, None, f"데이터 처리 중 오류 발생: {e}"

df, model, le, error_msg = load_data_and_process()

# ------------------------------------------------------
# 4. 메인 화면 구성
# ------------------------------------------------------
st.title("⬢ 송도국제도시 육각형(Hexagon) 상권 분석")

# 에러 발생 시 상세 메시지 출력
if error_msg:
    st.error(f"❌ 시스템 실행 불가: {error_msg}")
    
    if "commercial_data_v2.csv" in str(error_msg):
        st.warning("💡 해결법: 터미널에서 'py step1_hybrid.py'를 실행하세요.")
    elif "models" in str(error_msg) or "xgboost" in str(error_msg):
        st.warning("💡 해결법: 모델 파일이 없습니다. 터미널에서 'py step2_train.py'를 실행하세요.")
    elif "h3" in str(error_msg):
        st.warning("💡 해결법: H3 라이브러리 문제입니다. 'py -m pip install h3'를 다시 실행해보세요.")
    st.stop()

# 3-1. 육각형 단위로 데이터 그룹화 (평균내기)
hex_data = df.groupby('h3_index').mean(numeric_only=True).reset_index()
hex_data['상가수_count'] = df.groupby('h3_index')['상가이름'].count().values 

col_map, col_info = st.columns([2, 1])

with col_map:
    m = folium.Map(location=[37.3928, 126.6392], zoom_start=14, tiles="CartoDB dark_matter")

    for _, row in hex_data.iterrows():
        hex_boundary = get_h3_boundary(row['h3_index'])
        
        val = row['유동인구']
        color = '#FF0000' if val > 50000 else '#FFA500' if val > 30000 else '#00D4FF'
        
        folium.Polygon(
            locations=hex_boundary,
            color=color,
            weight=1,
            fill=True,
            fill_color=color,
            fill_opacity=0.4,
            tooltip=f"유동인구: {int(val):,}명"
        ).add_to(m)

    output = st_folium(m, height=600, width="100%")

# ------------------------------------------------------
# 5. 분석 로직
# ------------------------------------------------------
with col_info:
    st.subheader("📊 구역 정밀 분석")
    
    if output['last_clicked']:
        clicked_lat = output['last_clicked']['lat']
        clicked_lng = output['last_clicked']['lng']
        
        clicked_h3 = get_h3_hex(clicked_lat, clicked_lng, 9)
        selected_hex = hex_data[hex_data['h3_index'] == clicked_h3]
        
        if not selected_hex.empty:
            data = selected_hex.iloc[0]
            
            # 예측
            cols = ['지역_code', '유동인구', '임대료', '금리', '상가수', '폐업률', '지하철역수', '주차장수', '입주예정물량']
            try:
                r_code = le.transform(['송도동'])[0]
            except:
                r_code = 0
                
            input_data = pd.DataFrame([[
                r_code, data['유동인구'], data['임대료'], data['금리'], 
                data['상가수'], data['폐업률'], data['지하철역수'], 
                data['주차장수'], data['입주예정물량']
            ]], columns=cols)
            
            pred_vacancy = model.predict(input_data)[0]
            
            # 결과 표시
            st.markdown(f"### 📍 선택된 블럭 (H3)")
            
            color = "red" if pred_vacancy > 10 else "orange" if pred_vacancy > 5 else "#00D4FF"
            st.markdown(f"""
            <div style="text-align:center; padding:15px; border:2px solid {color}; border-radius:10px; background-color:#222;">
                <h2 style="color:{color}; margin:0;">{pred_vacancy:.2f}%</h2>
                <small style="color:#ccc;">예상 공실률</small>
            </div>
            """, unsafe_allow_html=True)
            
            st.divider()
            c1, c2 = st.columns(2)
            c1.metric("평균 임대료", f"{data['임대료']:.1f}만원")
            c2.metric("유동인구", f"{int(data['유동인구']):,}명")
            
            # GPT 리포트
            st.divider()
            api_key = st.text_input("OpenAI API Key", type="password")
            if api_key:
                with st.spinner("분석 중..."):
                    try:
                        client = OpenAI(api_key=api_key)
                        prompt = f"송도 상권 분석: 공실률 {pred_vacancy:.2f}%, 유동인구 {int(data['유동인구'])}명. 창업 조언해줘."
                        response = client.chat.completions.create(model="gpt-4o-mini", messages=[{"role":"user", "content":prompt}])
                        st.info(response.choices[0].message.content)
                    except:
                        st.error("API 키 오류")
        else:
            st.warning("데이터가 없는 구역입니다.")
    else:
        st.info("👈 지도 위의 육각형을 클릭하세요.")
