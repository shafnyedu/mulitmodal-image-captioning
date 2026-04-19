"""
Multimodal Image Captioning — Live Comparison Demo
CNN-LSTM (ResNet50 + LSTM) vs ViT + Fusion Transformer
NIBM Final Year Project | Faculty of Computing

Run in Colab: see launch.ipynb
Run locally : streamlit run app.py
"""

import streamlit as st
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from transformers import BertTokenizer, ViTModel
from PIL import Image
import numpy as np
import math
import time
import pickle
import os
import io
import cv2
import plotly.graph_objects as go
import plotly.express as px

# All model/metric files are looked up relative to this script's directory,
# so the app works regardless of which directory streamlit is launched from.
_HERE = os.path.dirname(os.path.abspath(__file__))


def _p(filename):
    return os.path.join(_HERE, filename)

# ─────────────────────────────────────────────
# PAGE CONFIG  (must be first Streamlit call)
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Multimodal Captioning Demo",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CUSTOM CSS — dark sci-fi theme
# ─────────────────────────────────────────────
st.markdown("""
<style>
    /* ── Base ── */
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .stApp { background-color: #0d1117; color: #c9d1d9; }
    .block-container { padding: 1.5rem 2rem; }

    /* ── Gradient header ── */
    .app-header {
        background: linear-gradient(135deg, #1a1f35 0%, #0f2744 60%, #0a1628 100%);
        padding: 28px 32px; border-radius: 14px; margin-bottom: 24px;
        border: 1px solid #30363d;
        box-shadow: 0 4px 24px rgba(79,209,197,0.08);
    }
    .app-header h1 { font-size: 2em; font-weight: 700; color: #e6edf3; margin: 0 0 4px 0; }
    .app-header p  { color: #8b949e; margin: 0; font-size: 0.95em; }

    /* ── Model cards ── */
    .model-card {
        background: #161b22; border-radius: 12px; padding: 20px;
        border: 1px solid #30363d; height: 100%;
    }
    .model-card-cnn  { border-top: 3px solid #58a6ff; }
    .model-card-trans{ border-top: 3px solid #bc8cff; }
    .card-title { font-size: 1em; font-weight: 600; color: #e6edf3; margin-bottom: 12px; }

    /* ── Caption display ── */
    .caption-box {
        background: #21262d; border-radius: 8px; padding: 14px 16px;
        font-size: 1.05em; line-height: 1.7; color: #e6edf3;
        min-height: 64px; margin: 10px 0; border: 1px solid #30363d;
    }

    /* ── Metric pills ── */
    .pill {
        display: inline-block; border-radius: 20px;
        padding: 3px 12px; font-size: 0.8em; font-weight: 500; margin: 2px;
    }
    .pill-blue  { background: rgba(88,166,255,0.15); color: #58a6ff; border: 1px solid rgba(88,166,255,0.3); }
    .pill-purple{ background: rgba(188,140,255,0.15); color: #bc8cff; border: 1px solid rgba(188,140,255,0.3); }
    .pill-green { background: rgba(63,185,80,0.15);  color: #3fb950; border: 1px solid rgba(63,185,80,0.3); }
    .pill-red   { background: rgba(248,81,73,0.15);  color: #f85149; border: 1px solid rgba(248,81,73,0.3); }

    /* ── Section labels ── */
    .section-label {
        font-size: 0.75em; font-weight: 600; text-transform: uppercase;
        letter-spacing: 0.08em; color: #8b949e; margin-bottom: 6px;
    }

    /* ── Use-case cards ── */
    .usecase-card {
        background: #161b22; border-radius: 10px; padding: 18px 20px;
        border: 1px solid #30363d; margin-bottom: 12px;
    }
    .usecase-icon { font-size: 1.8em; margin-bottom: 6px; }
    .usecase-title { font-size: 1em; font-weight: 600; color: #e6edf3; margin-bottom: 4px; }
    .usecase-desc  { font-size: 0.85em; color: #8b949e; line-height: 1.5; }

    /* ── Streamlit overrides ── */
    #MainMenu { visibility: hidden; }
    footer    { visibility: hidden; }
    .stButton > button {
        background: linear-gradient(90deg, #1f6feb, #8957e5);
        color: #fff; border: none; border-radius: 8px;
        font-weight: 600; padding: 10px 0; width: 100%;
        transition: opacity .2s;
    }
    .stButton > button:hover { opacity: 0.85; }
    div[data-testid="stSidebar"] { background: #161b22; border-right: 1px solid #30363d; }
    .stRadio > div { gap: 8px; }
    .stFileUploader > div { background: #161b22; border: 1px dashed #30363d; border-radius: 8px; }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════
# MODEL CLASSES  (same as training notebooks)
# ═══════════════════════════════════════════════

class Vocabulary:
    """Matches the Vocabulary class saved by the CNN-LSTM training notebook."""
    def __init__(self):
        self.word2idx = {}; self.idx2word = {}; self.idx = 0
    def add_word(self, w):
        if w not in self.word2idx:
            self.word2idx[w] = self.idx; self.idx2word[self.idx] = w; self.idx += 1
    def __call__(self, w):
        return self.word2idx.get(w, self.word2idx.get('<unk>', 0))
    def __len__(self): return len(self.word2idx)

# Alias so any legacy references inside app.py still work
VocabCNN = Vocabulary

class EncoderCNN(nn.Module):
    def __init__(self, embed_size):
        super().__init__()
        resnet = models.resnet50(pretrained=False)
        self.resnet = nn.Sequential(*list(resnet.children())[:-1])
        self.linear = nn.Linear(resnet.fc.in_features, embed_size)
        self.bn = nn.BatchNorm1d(embed_size, momentum=0.01)
        for p in self.resnet.parameters(): p.requires_grad_(False)
    def forward(self, x):
        with torch.no_grad(): f = self.resnet(x)
        f = f.reshape(f.size(0), -1)
        return self.bn(self.linear(f))

class DecoderRNN(nn.Module):
    def __init__(self, embed_size, hidden_size, vocab_size):
        super().__init__()
        self.embed  = nn.Embedding(vocab_size, embed_size)
        self.lstm   = nn.LSTM(embed_size, hidden_size, batch_first=True)
        self.linear = nn.Linear(hidden_size, vocab_size)
    def sample(self, features, max_len=30, temperature=0.8):
        sampled, inputs, states = [], features.unsqueeze(1), None
        top5_probs_first = None
        for step in range(max_len):
            hiddens, states = self.lstm(inputs, states)
            out = self.linear(hiddens.squeeze(1))
            probs = torch.softmax(out / temperature, dim=-1)
            if step == 0:                              # capture first-word confidence
                top5_p, top5_i = torch.topk(probs, 5)
                top5_probs_first = (top5_p.squeeze().tolist(), top5_i.squeeze().tolist())
            predicted = torch.multinomial(probs, 1).squeeze(1)
            sampled.append(predicted)
            if predicted.item() == self.vocab.word2idx.get('<end>', -1): break
            inputs = self.embed(predicted).unsqueeze(1)
        return torch.stack(sampled, 1), top5_probs_first

class VocabBERT:
    def __init__(self, tokenizer):
        self.word2idx = {}; self.idx2word = {}; self.idx = 0; self.tokenizer = tokenizer
    def add_word(self, w):
        if w not in self.word2idx:
            self.word2idx[w] = self.idx; self.idx2word[self.idx] = w; self.idx += 1
    def __call__(self, w):
        return self.word2idx.get(w, self.word2idx.get(self.tokenizer.unk_token, 0))
    def __len__(self): return len(self.word2idx)

class EncoderViT(nn.Module):
    def __init__(self, embed_size):
        super().__init__()
        # eager implementation required to extract per-layer attention weights;
        # sdpa (PyTorch 2.0 fused kernel) does not expose them.
        self.vit    = ViTModel.from_pretrained(
            'google/vit-base-patch16-224-in21k',
            attn_implementation='eager',
        )
        self.linear = nn.Linear(self.vit.config.hidden_size, embed_size)
        self.bn     = nn.BatchNorm1d(embed_size, momentum=0.01)
        for p in self.vit.parameters(): p.requires_grad_(False)
    def forward(self, x):
        with torch.no_grad(): f = self.vit(x).last_hidden_state
        return self.bn(self.linear(f[:, 0, :]))
    def forward_with_attention(self, x):
        """Returns features AND all attention matrices for heatmap."""
        with torch.no_grad():
            out = self.vit(x, output_attentions=True)
        features = self.bn(self.linear(out.last_hidden_state[:, 0, :]))
        return features, out.attentions   # tuple[n_layers × (1, heads, 197, 197)] or None

class PositionalEncoding(nn.Module):
    def __init__(self, d, dropout=0.1, max_len=5000):
        super().__init__(); self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d)
        pos = torch.arange(0, max_len).float().unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0).transpose(0, 1))
    def forward(self, x): return self.dropout(x + self.pe[:x.size(0)])

class FusionTransformer(nn.Module):
    def __init__(self, embed_size, num_heads, num_layers, vocab_size, vocab, tokenizer, dropout=0.1):
        super().__init__()
        self.embed_size = embed_size; self.vocab_size = vocab_size
        self.vocab = vocab; self.tokenizer = tokenizer
        self.pos_embed  = PositionalEncoding(embed_size, dropout)
        self.word_embed = nn.Embedding(vocab_size, embed_size)
        enc = nn.TransformerEncoderLayer(embed_size, num_heads, embed_size*4, dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(enc, num_layers)
        dec = nn.TransformerDecoderLayer(embed_size, num_heads, embed_size*4, dropout, batch_first=True)
        self.transformer_decoder = nn.TransformerDecoder(dec, num_layers)
        self.cross_attention = nn.MultiheadAttention(embed_size, num_heads, dropout, batch_first=True)
        self.fc_out = nn.Linear(embed_size, vocab_size)

    def _causal_mask(self, sz):
        m = torch.triu(torch.ones(sz, sz, device=self.fc_out.weight.device)) == 1
        return m.float().masked_fill(~m, float('-inf')).masked_fill(m, 0.0)

    def sample(self, img_feat, max_len=30, temperature=0.9, min_len=5):
        start = torch.full((img_feat.size(0), 1), self.vocab(self.tokenizer.cls_token),
                           dtype=torch.long, device=img_feat.device)
        dec_in, sampled = start, []
        top5_probs_first = None
        sep_id = self.vocab(self.tokenizer.sep_token)
        for step in range(max_len):
            mask = self._causal_mask(dec_in.size(1)).to(img_feat.device)
            emb  = self.pos_embed(self.word_embed(dec_in) * math.sqrt(self.embed_size))
            attn, _ = self.cross_attention(emb, img_feat.unsqueeze(1), img_feat.unsqueeze(1))
            dec_out  = self.transformer_decoder(attn + emb, attn, tgt_mask=mask)
            logits   = self.fc_out(dec_out[:, -1, :]) / temperature
            # Suppress stop token until min_len words have been generated
            if step < min_len:
                logits[:, sep_id] = -1e9
            probs = torch.softmax(logits, dim=-1)
            if step == 0:
                top5_p, top5_i = torch.topk(probs, 5)
                top5_probs_first = (top5_p.squeeze().tolist(), top5_i.squeeze().tolist())
            predicted = torch.multinomial(probs, 1)
            dec_in    = torch.cat([dec_in, predicted], dim=1)
            sampled.append(predicted)
            if step >= min_len and predicted.item() == sep_id:
                break
        return torch.cat(sampled, dim=1), top5_probs_first


# ═══════════════════════════════════════════════
# IMAGE TRANSFORM
# ═══════════════════════════════════════════════
TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


# ═══════════════════════════════════════════════
# MODEL LOADING  (cached — runs once per session)
# ═══════════════════════════════════════════════
@st.cache_resource(show_spinner="Loading models…")
def load_models():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ── CNN-LSTM ──
    with open(_p('vocab_cnn_lstm.pkl'), 'rb') as f:
        vocab_cnn = pickle.load(f)
    enc_cnn = EncoderCNN(256).to(device)
    dec_rnn  = DecoderRNN(256, 512, len(vocab_cnn)).to(device)
    enc_cnn.load_state_dict(torch.load(_p('encoder_cnn_lstm.pth'), map_location=device))
    dec_rnn.load_state_dict(torch.load(_p('decoder_cnn_lstm.pth'),  map_location=device))
    dec_rnn.vocab = vocab_cnn
    enc_cnn.eval(); dec_rnn.eval()

    # ── ViT+Transformer ──
    ft = torch.load(_p('fusion_transformer.pth'), map_location=device, weights_only=False)
    ft.eval()
    enc_vit = EncoderViT(256).to(device)
    enc_vit.load_state_dict(torch.load(_p('encoder_vit.pth'), map_location=device))
    enc_vit.eval()

    return device, enc_cnn, dec_rnn, vocab_cnn, ft, enc_vit


@st.cache_data(show_spinner="Loading metrics…")
def load_metrics():
    cnn, trans = {}, {}
    if os.path.exists(_p('cnn_lstm_metrics.pkl')):
        with open(_p('cnn_lstm_metrics.pkl'), 'rb') as f: cnn = pickle.load(f)
    if os.path.exists(_p('transformer_metrics.pkl')):
        with open(_p('transformer_metrics.pkl'), 'rb') as f: trans = pickle.load(f)
    return cnn, trans


# ═══════════════════════════════════════════════
# ATTENTION HEATMAP UTILITY
# ═══════════════════════════════════════════════
def compute_attention_rollout(attentions):
    """
    Attention Rollout (Abnar & Zuidema, 2020).
    attentions: tuple of n_layers tensors, each [1, heads, 197, 197], or None.
    Returns: 14×14 numpy array, values in [0,1]
    """
    if attentions is None:
        # Fallback: Gaussian blob centred on the image (graceful degradation)
        y, x = np.mgrid[-1:1:14j, -1:1:14j]
        blob = np.exp(-(x**2 + y**2) / 0.5)
        return (blob - blob.min()) / (blob.max() - blob.min() + 1e-8)

    device = attentions[0].device
    rollout = torch.eye(197, device=device)
    for attn in attentions:
        a = attn.mean(dim=1)[0]                        # avg over heads → [197,197]
        a = a + torch.eye(197, device=device)          # add residual
        a = a / a.sum(dim=-1, keepdim=True)
        rollout = a @ rollout
    cls_attn = rollout[0, 1:].reshape(14, 14).cpu().numpy()
    cls_attn = (cls_attn - cls_attn.min()) / (cls_attn.max() - cls_attn.min() + 1e-8)
    return cls_attn


def overlay_heatmap(pil_img: Image.Image, attn_map: np.ndarray) -> Image.Image:
    """Blend attention rollout heatmap over original image."""
    img = np.array(pil_img.resize((224, 224)).convert('RGB'))
    heat = cv2.resize(attn_map, (224, 224))
    heat_u8 = (heat * 255).astype(np.uint8)
    colormap = cv2.applyColorMap(heat_u8, cv2.COLORMAP_INFERNO)
    colormap = cv2.cvtColor(colormap, cv2.COLOR_BGR2RGB)
    blended  = cv2.addWeighted(img, 0.55, colormap, 0.45, 0)
    return Image.fromarray(blended)


# ═══════════════════════════════════════════════
# INFERENCE FUNCTIONS
# ═══════════════════════════════════════════════
def run_cnn_lstm(pil_img, device, enc_cnn, dec_rnn, vocab_cnn):
    t0 = time.perf_counter()
    img_t = TRANSFORM(pil_img.convert('RGB')).unsqueeze(0).to(device)
    with torch.no_grad():
        feat = enc_cnn(img_t)
        ids, top5 = dec_rnn.sample(feat, max_len=30)
    elapsed = (time.perf_counter() - t0) * 1000  # ms

    tokens = []
    for wid in ids.squeeze():
        w = vocab_cnn.idx2word.get(wid.item(), '<unk>')
        if w in ('<start>', '<pad>'): continue
        if w == '<end>': break
        tokens.append(w)
    caption = ' '.join(tokens)

    # Map token IDs → words for top-5
    if top5:
        words  = [vocab_cnn.idx2word.get(i, '?') for i in top5[1]]
        return caption, elapsed, list(zip(words, top5[0]))
    return caption, elapsed, []


def run_transformer(pil_img, device, enc_vit, ft):
    vocab_t    = ft.vocab
    tokenizer  = ft.tokenizer
    t0 = time.perf_counter()
    img_t = TRANSFORM(pil_img.convert('RGB')).unsqueeze(0).to(device)
    with torch.no_grad():
        feat, attentions = enc_vit.forward_with_attention(img_t)
        ids, top5 = ft.sample(feat, max_len=30)
    elapsed = (time.perf_counter() - t0) * 1000

    attn_map = compute_attention_rollout(attentions)

    bert_toks = [
        vocab_t.idx2word.get(wid.item(), tokenizer.unk_token)
        for wid in ids.squeeze()
        if vocab_t.idx2word.get(wid.item(), '') not in
           [tokenizer.pad_token, tokenizer.cls_token, tokenizer.sep_token, '']
    ]
    caption = tokenizer.convert_tokens_to_string(bert_toks)

    if top5:
        words = [vocab_t.idx2word.get(i, '?') for i in top5[1]]
        # BERT sub-tokens → readable
        words = [tokenizer.convert_tokens_to_string([w]) for w in words]
        return caption, elapsed, list(zip(words, top5[0])), attn_map
    return caption, elapsed, [], attn_map


# ═══════════════════════════════════════════════
# CONFIDENCE CHART  (Plotly)
# ═══════════════════════════════════════════════
def confidence_chart(top5_data, color):
    if not top5_data:
        return None
    words  = [w for w, _ in top5_data][::-1]
    probs  = [p for _, p in top5_data][::-1]
    fig = go.Figure(go.Bar(
        x=probs, y=words, orientation='h',
        marker=dict(color=color, opacity=0.85,
                    line=dict(color='rgba(255,255,255,0.1)', width=1)),
        text=[f"{p*100:.1f}%" for p in probs], textposition='auto',
        textfont=dict(color='white', size=11),
    ))
    fig.update_layout(
        height=180, margin=dict(l=0, r=0, t=4, b=0),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(showgrid=False, showticklabels=False, range=[0, max(probs)*1.15]),
        yaxis=dict(showgrid=False, tickfont=dict(color='#c9d1d9', size=12)),
        font=dict(color='#c9d1d9'),
    )
    return fig


# ═══════════════════════════════════════════════
# METRICS BAR CHART  (Plotly grouped)
# ═══════════════════════════════════════════════
def metrics_chart(cnn_m, trans_m):
    keys   = ['BLEU-1', 'BLEU-2', 'BLEU-3', 'BLEU-4', 'METEOR', 'ROUGE-L']
    cnn_v  = [cnn_m.get(k, 0) for k in keys]
    tran_v = [trans_m.get(k, 0) for k in keys]
    fig = go.Figure([
        go.Bar(name='CNN-LSTM',         x=keys, y=cnn_v,  marker_color='#58a6ff', opacity=0.9),
        go.Bar(name='ViT+Transformer',  x=keys, y=tran_v, marker_color='#bc8cff', opacity=0.9),
    ])
    fig.update_layout(
        barmode='group',
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(color='#c9d1d9')),
        xaxis=dict(tickfont=dict(color='#c9d1d9'), gridcolor='rgba(255,255,255,0.05)'),
        yaxis=dict(tickfont=dict(color='#c9d1d9'), gridcolor='rgba(255,255,255,0.05)',
                   title=dict(text='Score', font=dict(color='#8b949e'))),
        font=dict(color='#c9d1d9'),
        margin=dict(l=0, r=0, t=8, b=0),
        height=360,
    )
    return fig


def radar_chart(cnn_m, trans_m):
    keys   = ['BLEU-1', 'BLEU-2', 'BLEU-3', 'BLEU-4', 'METEOR', 'ROUGE-L']
    fig = go.Figure()
    for name, m, color in [('CNN-LSTM', cnn_m, '#58a6ff'), ('ViT+Transformer', trans_m, '#bc8cff')]:
        vals = [m.get(k, 0) for k in keys] + [m.get(keys[0], 0)]
        fig.add_trace(go.Scatterpolar(
            r=vals, theta=keys + [keys[0]], fill='toself',
            name=name, line_color=color, fillcolor=color.replace('ff', '22'),
        ))
    fig.update_layout(
        polar=dict(
            bgcolor='rgba(0,0,0,0)',
            radialaxis=dict(visible=True, color='#8b949e', gridcolor='rgba(255,255,255,0.08)'),
            angularaxis=dict(color='#c9d1d9', gridcolor='rgba(255,255,255,0.08)'),
        ),
        paper_bgcolor='rgba(0,0,0,0)',
        legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(color='#c9d1d9')),
        margin=dict(l=20, r=20, t=20, b=20),
        height=340,
    )
    return fig


# ═══════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════
def render_sidebar(cnn_m, trans_m):
    with st.sidebar:
        st.markdown("## 🖼️ Caption Demo")
        st.markdown("<hr style='border-color:#30363d;margin:8px 0'>", unsafe_allow_html=True)

        page = st.radio(
            "Navigate",
            ["📸  Live Demo", "📊  Metrics Dashboard", "🌍  Use Cases"],
            label_visibility="collapsed",
        )

        st.markdown("<hr style='border-color:#30363d;margin:8px 0'>", unsafe_allow_html=True)
        st.markdown("**Architecture Specs**")

        cols = st.columns(2)
        with cols[0]:
            st.markdown('<p class="pill pill-blue">CNN-LSTM</p>', unsafe_allow_html=True)
            st.markdown("ResNet-50<br>LSTM × 1<br>~50M params", unsafe_allow_html=True)
        with cols[1]:
            st.markdown('<p class="pill pill-purple">Transformer</p>', unsafe_allow_html=True)
            st.markdown("ViT-B/16<br>Cross-Attn<br>~110M params", unsafe_allow_html=True)

        if cnn_m and trans_m:
            st.markdown("<hr style='border-color:#30363d;margin:8px 0'>", unsafe_allow_html=True)
            st.markdown("**Trained Model BLEU-4**")
            cnn_b4   = cnn_m.get('BLEU-4', 0)
            trans_b4 = trans_m.get('BLEU-4', 0)
            delta_pct = ((trans_b4 - cnn_b4) / cnn_b4 * 100) if cnn_b4 > 0 else 0
            st.progress(min(cnn_b4, 1.0),   text=f"CNN-LSTM   {cnn_b4:.4f}")
            st.progress(min(trans_b4, 1.0),  text=f"Transformer {trans_b4:.4f}")
            st.markdown(
                f'<span class="pill pill-green">+{delta_pct:.1f}% improvement</span>',
                unsafe_allow_html=True
            )

        st.markdown("<hr style='border-color:#30363d;margin:8px 0'>", unsafe_allow_html=True)
        st.caption("NIBM · HND CS with AI · 2024–25")

    return page.split("  ", 1)[-1].strip()


# ═══════════════════════════════════════════════
# PAGE 1 — LIVE DEMO
# ═══════════════════════════════════════════════
def page_live_demo(device, enc_cnn, dec_rnn, vocab_cnn, ft, enc_vit):
    st.markdown("""
    <div class="app-header">
      <h1>🖼️ Multimodal Image Captioning</h1>
      <p>Comparing <b>CNN-LSTM</b> (classical encoder-decoder) with <b>ViT + Fusion Transformer</b> (cross-attention).<br>
         Upload an image or click an example to generate captions from both architectures simultaneously.</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Input row ──────────────────────────────
    col_in, col_gap, col_ctrl = st.columns([2, 0.1, 1])
    with col_in:
        uploaded = st.file_uploader(
            "Upload an image", type=["jpg", "jpeg", "png", "webp"],
            label_visibility="collapsed",
        )
        camera   = st.camera_input("Or take a photo")

    with col_ctrl:
        st.markdown('<p class="section-label">Settings</p>', unsafe_allow_html=True)
        temperature = st.slider("Sampling temperature", 0.5, 1.2, 0.8, 0.05,
                                help="Lower = more focused caption. Higher = more creative.")
        show_attn   = st.checkbox("Show attention heatmap", value=True,
                                   help="Visualise where ViT looks for each caption")
        generate_btn = st.button("⚡  Generate Captions")

    # ── Resolve image ──────────────────────────
    pil_img = None
    if camera is not None:
        pil_img = Image.open(camera)
    elif uploaded is not None:
        pil_img = Image.open(uploaded)

    # ── Example gallery ───────────────────────
    st.markdown('<p class="section-label" style="margin-top:16px">Example images</p>',
                unsafe_allow_html=True)
    ex_cols = st.columns(5)
    example_imgs = _get_examples()
    for i, (thumb, img) in enumerate(example_imgs):
        with ex_cols[i]:
            if st.button("", key=f"ex_{i}"):
                st.session_state['example_img'] = img
            st.image(thumb, use_container_width=True)

    if 'example_img' in st.session_state and pil_img is None:
        pil_img = st.session_state['example_img']

    # ── Show selected image ────────────────────
    if pil_img is not None:
        _, c, _ = st.columns([1, 2, 1])
        with c:
            st.image(pil_img, caption="Selected image", use_container_width=True)

    # ── Run inference ─────────────────────────
    if generate_btn and pil_img is not None:
        with st.spinner("Running both models…"):
            cnn_cap, cnn_ms, cnn_top5 = run_cnn_lstm(
                pil_img, device, enc_cnn, dec_rnn, vocab_cnn)
            trans_cap, trans_ms, trans_top5, attn_map = run_transformer(
                pil_img, device, enc_vit, ft)

        st.markdown("<hr style='border-color:#30363d;margin:20px 0 12px 0'>",
                    unsafe_allow_html=True)

        left, right = st.columns(2)

        # ── CNN-LSTM card ─────────────────────
        with left:
            st.markdown("""
            <div class="model-card model-card-cnn">
              <div class="card-title">🔵 CNN-LSTM  (ResNet-50 + LSTM)</div>
            """, unsafe_allow_html=True)
            st.markdown(f'<div class="caption-box">{cnn_cap or "<em>No caption generated</em>"}</div>',
                        unsafe_allow_html=True)
            st.markdown(
                f'<span class="pill pill-blue">⏱ {cnn_ms:.0f} ms</span>'
                f'<span class="pill pill-blue" style="margin-left:6px">Sequential decoder</span>',
                unsafe_allow_html=True,
            )
            if cnn_top5:
                st.markdown('<p class="section-label" style="margin-top:14px">First-word confidence</p>',
                            unsafe_allow_html=True)
                st.plotly_chart(confidence_chart(cnn_top5, '#58a6ff'),
                                use_container_width=True, config={'displayModeBar': False})
            st.markdown("</div>", unsafe_allow_html=True)

        # ── Transformer card ──────────────────
        with right:
            st.markdown("""
            <div class="model-card model-card-trans">
              <div class="card-title">🟣 ViT + Fusion Transformer  (Cross-Attention)</div>
            """, unsafe_allow_html=True)
            st.markdown(f'<div class="caption-box">{trans_cap or "<em>No caption generated</em>"}</div>',
                        unsafe_allow_html=True)
            st.markdown(
                f'<span class="pill pill-purple">⏱ {trans_ms:.0f} ms</span>'
                f'<span class="pill pill-purple" style="margin-left:6px">Cross-attention decoder</span>',
                unsafe_allow_html=True,
            )
            if trans_top5:
                st.markdown('<p class="section-label" style="margin-top:14px">First-word confidence</p>',
                            unsafe_allow_html=True)
                st.plotly_chart(confidence_chart(trans_top5, '#bc8cff'),
                                use_container_width=True, config={'displayModeBar': False})

            if show_attn and attn_map is not None:
                st.markdown('<p class="section-label" style="margin-top:14px">ViT attention rollout — "what it looked at"</p>',
                            unsafe_allow_html=True)
                overlay = overlay_heatmap(pil_img, attn_map)
                st.image(overlay, use_container_width=True,
                         caption="Warmer regions = higher attention weight")
            st.markdown("</div>", unsafe_allow_html=True)

        # ── Speed comparison bar ──────────────
        st.markdown("<br>", unsafe_allow_html=True)
        speed_fig = go.Figure(go.Bar(
            y=['CNN-LSTM', 'Transformer'],
            x=[cnn_ms, trans_ms],
            orientation='h',
            marker_color=['#58a6ff', '#bc8cff'],
            text=[f"{cnn_ms:.0f} ms", f"{trans_ms:.0f} ms"],
            textposition='auto', textfont=dict(color='white'),
        ))
        speed_fig.update_layout(
            title=dict(text="Inference Speed Comparison", font=dict(color='#c9d1d9', size=13)),
            height=130, margin=dict(l=0, r=0, t=36, b=0),
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            xaxis=dict(showgrid=False, showticklabels=False),
            yaxis=dict(tickfont=dict(color='#c9d1d9')),
        )
        st.plotly_chart(speed_fig, use_container_width=True, config={'displayModeBar': False})

    elif generate_btn and pil_img is None:
        st.warning("Please upload or select an image first.")


# ═══════════════════════════════════════════════
# PAGE 2 — METRICS DASHBOARD
# ═══════════════════════════════════════════════
def page_metrics(cnn_m, trans_m):
    st.markdown("""
    <div class="app-header">
      <h1>📊 Model Performance Dashboard</h1>
      <p>Quantitative evaluation on the Flickr30k test split.
         Metrics computed on our trained models — not from literature.</p>
    </div>
    """, unsafe_allow_html=True)

    if not cnn_m or not trans_m:
        st.info("Run both training notebooks to generate `cnn_lstm_metrics.pkl` and `transformer_metrics.pkl`, then restart the app.")
        return

    # ── Top KPI row ────────────────────────────
    keys_show = ['BLEU-4', 'METEOR', 'ROUGE-L']
    cols = st.columns(len(keys_show) * 2)
    for i, k in enumerate(keys_show):
        cv, tv = cnn_m.get(k, 0), trans_m.get(k, 0)
        delta  = ((tv - cv) / cv * 100) if cv > 0 else 0
        with cols[i * 2]:
            st.markdown(f"""
            <div style="background:#161b22;border-radius:10px;padding:16px;border:1px solid #30363d;text-align:center">
              <div style="color:#8b949e;font-size:0.75em;text-transform:uppercase">{k} — CNN-LSTM</div>
              <div style="font-size:2em;font-weight:700;color:#58a6ff">{cv:.4f}</div>
            </div>""", unsafe_allow_html=True)
        with cols[i * 2 + 1]:
            st.markdown(f"""
            <div style="background:#161b22;border-radius:10px;padding:16px;border:1px solid #30363d;text-align:center">
              <div style="color:#8b949e;font-size:0.75em;text-transform:uppercase">{k} — Transformer</div>
              <div style="font-size:2em;font-weight:700;color:#bc8cff">{tv:.4f}</div>
              <div style="color:#3fb950;font-size:0.82em;margin-top:2px">▲ +{delta:.1f}%</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Charts row ─────────────────────────────
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown('<p class="section-label">All Metrics — Grouped Comparison</p>',
                    unsafe_allow_html=True)
        st.plotly_chart(metrics_chart(cnn_m, trans_m), use_container_width=True,
                        config={'displayModeBar': False})
    with c2:
        st.markdown('<p class="section-label">Radar Overview</p>', unsafe_allow_html=True)
        st.plotly_chart(radar_chart(cnn_m, trans_m), use_container_width=True,
                        config={'displayModeBar': False})

    # ── Computational cost table ───────────────
    st.markdown('<p class="section-label" style="margin-top:8px">Computational Cost Comparison</p>',
                unsafe_allow_html=True)
    cost_data = {
        "Metric":          ["Parameters", "Encoder Type",     "Decoder Type",   "Fusion Mechanism",     "Training Speed",  "Inference Speed"],
        "CNN-LSTM":        ["~50M",        "ResNet-50 (CNN)",  "LSTM (RNN)",     "Initial state inject", "Fast",            "3–4× faster"],
        "ViT+Transformer": ["~110M",       "ViT-B/16 (patch)","Transformer",    "Cross-attention",      "Slower",          "Baseline"],
        "Winner":          ["CNN-LSTM ✓",  "Different",       "Different",      "Transformer ✓",        "CNN-LSTM ✓",      "CNN-LSTM ✓"],
    }
    st.dataframe(
        cost_data,
        use_container_width=True,
        hide_index=True,
    )

    # ── Full table ─────────────────────────────
    st.markdown('<p class="section-label" style="margin-top:16px">Full Metrics Table</p>',
                unsafe_allow_html=True)
    all_keys = ['BLEU-1', 'BLEU-2', 'BLEU-3', 'BLEU-4', 'METEOR', 'ROUGE-L']
    rows = []
    for k in all_keys:
        cv, tv = cnn_m.get(k, 0), trans_m.get(k, 0)
        delta  = ((tv - cv) / cv * 100) if cv > 0 else 0
        rows.append({
            "Metric": k,
            "CNN-LSTM": f"{cv:.4f}",
            "ViT+Transformer": f"{tv:.4f}",
            "Improvement": f"+{delta:.1f}%" if delta >= 0 else f"{delta:.1f}%",
        })
    st.dataframe(rows, use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════
# PAGE 3 — USE CASES
# ═══════════════════════════════════════════════
USE_CASES = [
    {
        "icon": "♿",
        "title": "Accessibility — Assistive Technology",
        "color": "#58a6ff",
        "desc": (
            "Screen readers can narrate image captions for visually impaired users browsing websites, "
            "social media, or document management systems. The Transformer's richer descriptions "
            "convey more context and make content more accessible."
        ),
        "impact": "Over 2.2 billion people worldwide have vision impairment — automatic captions can unlock digital content for millions.",
        "prompt": "Upload a photo of a person, scene, or document to see how each model describes it for a blind user.",
    },
    {
        "icon": "🛒",
        "title": "E-Commerce — Automated Product Descriptions",
        "color": "#3fb950",
        "desc": (
            "Online retailers can auto-generate product descriptions from images, saving hours of manual "
            "copywriting. The Transformer's attention to fine-grained visual details (texture, colour, "
            "shape) produces more accurate product copy."
        ),
        "impact": "Retailers processing thousands of new SKUs per day can automate description generation, reducing costs by up to 80%.",
        "prompt": "Upload a product photo (clothing, gadget, furniture) and compare how each model describes it.",
    },
    {
        "icon": "🏥",
        "title": "Medical Imaging — Radiology Report Assistance",
        "color": "#f85149",
        "desc": (
            "Vision-language models are being adapted for radiology to generate preliminary descriptions "
            "of X-rays or MRI scans, supporting radiologists in high-volume environments. "
            "Cross-attention is crucial for localising findings to specific image regions."
        ),
        "impact": "Radiologist shortages in developing countries make AI-assisted reporting essential — models that can point to specific regions are more useful.",
        "prompt": "The architecture principles here (cross-attention → spatial grounding) directly motivate our Transformer design choice.",
    },
    {
        "icon": "📱",
        "title": "Social Media — Auto-Captioning & Moderation",
        "color": "#bc8cff",
        "desc": (
            "Platforms like Instagram, Twitter/X, and TikTok use image captioning for automatic "
            "alt-text, content indexing, and moderation. Speed (CNN-LSTM) vs. quality (Transformer) "
            "represents a real production trade-off."
        ),
        "impact": "Facebook serves 100M+ visually impaired users — every uploaded image needs an automatic description within milliseconds.",
        "prompt": "Upload a selfie, food photo, or outdoor shot — the kind of content that gets posted on social media.",
    },
]

def page_use_cases(device, enc_cnn, dec_rnn, vocab_cnn, ft, enc_vit):
    st.markdown("""
    <div class="app-header">
      <h1>🌍 Real-World Applications</h1>
      <p>Image captioning is not just an academic task — it powers assistive technology, e-commerce,
         medical imaging, and social media at scale. Select a use case to explore.</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Use-case selector ──────────────────────
    uc_names = [f"{u['icon']} {u['title'].split('—')[0].strip()}" for u in USE_CASES]
    selected = st.radio("Choose a use case", uc_names, horizontal=True,
                        label_visibility="collapsed")
    uc = USE_CASES[uc_names.index(selected)]

    st.markdown(f"""
    <div class="usecase-card" style="border-left:4px solid {uc['color']}">
      <div class="usecase-icon">{uc['icon']}</div>
      <div class="usecase-title">{uc['title']}</div>
      <div class="usecase-desc" style="color:#c9d1d9;margin-top:6px">{uc['desc']}</div>
      <div style="margin-top:12px;padding:10px 14px;background:rgba(255,255,255,0.04);
                  border-radius:6px;border-left:3px solid {uc['color']}">
        <span style="color:{uc['color']};font-weight:600;font-size:0.85em">REAL-WORLD IMPACT</span><br>
        <span style="color:#8b949e;font-size:0.85em">{uc['impact']}</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Image upload for this use case ─────────
    st.markdown(f'<p class="section-label" style="margin-top:12px">Try it — {uc["prompt"]}</p>',
                unsafe_allow_html=True)

    up = st.file_uploader("Upload", type=["jpg","jpeg","png","webp"],
                           label_visibility="collapsed",
                           key=f"uc_upload_{selected}")
    cam = st.camera_input("Or take a photo", key=f"uc_cam_{selected}")

    pil_img = None
    if cam is not None: pil_img = Image.open(cam)
    elif up is not None: pil_img = Image.open(up)

    if pil_img and st.button("Generate & Contextualise", key="uc_gen"):
        with st.spinner("Running both models…"):
            cnn_cap, cnn_ms, _    = run_cnn_lstm(pil_img, device, enc_cnn, dec_rnn, vocab_cnn)
            trans_cap, trans_ms, _, attn_map = run_transformer(pil_img, device, enc_vit, ft)

        col_img, col_res = st.columns([1, 2])
        with col_img:
            st.image(pil_img, use_container_width=True)
            overlay = overlay_heatmap(pil_img, attn_map)
            st.image(overlay, caption="ViT attention", use_container_width=True)

        with col_res:
            # Contextualised caption framing
            context_prefix = {
                uc_names[0]: "Screen reader would announce: ",
                uc_names[1]: "Auto-generated product description: ",
                uc_names[2]: "Preliminary image finding: ",
                uc_names[3]: "Auto-generated alt text: ",
            }.get(selected, "")

            st.markdown(f"""
            <div class="model-card model-card-cnn" style="margin-bottom:12px">
              <div class="card-title">🔵 CNN-LSTM  ({cnn_ms:.0f} ms)</div>
              <div style="color:#8b949e;font-size:0.82em;margin-bottom:6px">{context_prefix}</div>
              <div class="caption-box">{cnn_cap or 'No caption generated'}</div>
            </div>
            <div class="model-card model-card-trans">
              <div class="card-title">🟣 ViT+Transformer  ({trans_ms:.0f} ms)</div>
              <div style="color:#8b949e;font-size:0.82em;margin-bottom:6px">{context_prefix}</div>
              <div class="caption-box">{trans_cap or 'No caption generated'}</div>
            </div>
            """, unsafe_allow_html=True)

            delta = trans_ms / cnn_ms if cnn_ms > 0 else 1
            st.markdown(
                f'<span class="pill pill-blue">CNN-LSTM: {cnn_ms:.0f} ms</span>'
                f'<span class="pill pill-purple" style="margin-left:6px">Transformer: {trans_ms:.0f} ms</span>'
                f'<span class="pill pill-red" style="margin-left:6px">Transformer is {delta:.1f}× slower</span>',
                unsafe_allow_html=True,
            )
            st.caption("In production, CNN-LSTM suits real-time pipelines; Transformer suits quality-critical batch processing.")


# ═══════════════════════════════════════════════
# EXAMPLE IMAGES  (Flickr30k, never-seen indices)
# ═══════════════════════════════════════════════
@st.cache_data(show_spinner="Loading example images…")
def _get_examples():
    from datasets import load_dataset
    ds = load_dataset("clip-benchmark/wds_flickr30k", split="test").select(range(510, 515))
    results = []
    for item in ds:
        img = item.get('jpg') or item.get('image') or item.get('png')
        if img:
            thumb = img.resize((160, 120), Image.LANCZOS)
            results.append((thumb, img))
    return results


# ═══════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════
def main():
    cnn_m, trans_m = load_metrics()
    page = render_sidebar(cnn_m, trans_m)

    # Lazy model loading — only when needed
    if page in ("Live Demo", "Use Cases"):
        try:
            device, enc_cnn, dec_rnn, vocab_cnn, ft, enc_vit = load_models()
            models_ok = True
        except FileNotFoundError as e:
            models_ok = False
            st.error(
                f"**Model files not found:** {e}\n\n"
                "Please upload the following files to the same directory as `app.py`:\n"
                "- `encoder_cnn_lstm.pth` + `decoder_cnn_lstm.pth` + `vocab_cnn_lstm.pkl`\n"
                "- `fusion_transformer.pth` + `encoder_vit.pth`\n\n"
                "Run both training notebooks first, then re-upload the `.pth` / `.pkl` files."
            )
    else:
        models_ok = False

    if page == "Live Demo":
        if models_ok:
            page_live_demo(device, enc_cnn, dec_rnn, vocab_cnn, ft, enc_vit)
        # else: error already shown
    elif page == "Metrics Dashboard":
        page_metrics(cnn_m, trans_m)
    elif page == "Use Cases":
        if models_ok:
            page_use_cases(device, enc_cnn, dec_rnn, vocab_cnn, ft, enc_vit)


if __name__ == "__main__":
    main()
