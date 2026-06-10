import { useCallback, useEffect, useMemo, useRef, useState } from "react";

// ─── FAQ DATASET ───────────────────────────────────────────────────────────────
const FAQ_DATA = [
  { q: "What is your return policy?", a: "You can return any item within 30 days of purchase for a full refund. Items must be unused and in original packaging. To initiate a return, visit our Returns Center or contact support." },
  { q: "How do I track my order?", a: "Once your order ships, you'll receive a tracking email with a link. You can also log into your account and go to 'My Orders' to see real-time tracking updates." },
  { q: "Do you offer free shipping?", a: "Yes! We offer free standard shipping on all orders over $50. Express and overnight shipping options are available at checkout for an additional fee." },
  { q: "How long does delivery take?", a: "Standard delivery takes 5–7 business days. Express delivery takes 2–3 business days. Overnight delivery is available for orders placed before 2 PM." },
  { q: "Can I change or cancel my order?", a: "Orders can be modified or cancelled within 1 hour of placement. After that, the order enters fulfillment and changes may not be possible. Contact support immediately if you need to make changes." },
  { q: "What payment methods do you accept?", a: "We accept Visa, MasterCard, American Express, PayPal, Apple Pay, Google Pay, and bank transfers. All transactions are secured with 256-bit SSL encryption." },
  { q: "Is my payment information secure?", a: "Absolutely. We use industry-standard SSL encryption and never store your full card details on our servers. All payments are processed through certified PCI-DSS compliant gateways." },
  { q: "How do I reset my password?", a: "Click 'Forgot Password' on the login page, enter your email address, and we'll send you a reset link. The link expires in 24 hours. Check your spam folder if you don't see the email." },
  { q: "How do I create an account?", a: "Click 'Sign Up' at the top of the page, fill in your name, email, and a password. You can also sign up using your Google or Facebook account for faster access." },
  { q: "Can I use multiple discount codes?", a: "Only one discount code can be applied per order. However, discount codes can be combined with our free shipping promotion if your order qualifies." },
  { q: "How do I apply a discount code?", a: "Enter your discount code in the 'Promo Code' field at checkout and click 'Apply'. The discount will be reflected in your order total before you confirm payment." },
  { q: "Do you ship internationally?", a: "Yes, we ship to over 50 countries worldwide. International shipping rates and delivery times vary by destination. Customs duties and taxes may apply and are the responsibility of the recipient." },
  { q: "What if I receive a damaged item?", a: "We're so sorry! Please contact our support team within 48 hours of delivery with photos of the damaged item and packaging. We'll arrange a replacement or full refund immediately." },
  { q: "How do I contact customer support?", a: "Our support team is available 24/7 via live chat on our website, by email at support@shop.com, or by phone at 1-800-SHOP-HELP. Average response time is under 2 hours." },
  { q: "Do you have a loyalty or rewards program?", a: "Yes! Our ShopRewards program gives you 1 point per $1 spent. Accumulate 100 points for a $5 discount. You also get bonus points on your birthday and for writing reviews." },
  { q: "Can I buy a gift card?", a: "Yes, digital and physical gift cards are available in denominations of $10, $25, $50, $100, and $200. Digital cards are delivered by email within minutes." },
  { q: "What is your privacy policy?", a: "We respect your privacy. We never sell your personal data to third parties. Your information is used only to process orders and improve your shopping experience. See our full Privacy Policy page for details." },
  { q: "How do I unsubscribe from emails?", a: "Click 'Unsubscribe' at the bottom of any marketing email, or go to Account Settings > Email Preferences. You'll stop receiving promotional emails within 48 hours." },
  { q: "Are your products eco-friendly?", a: "We're committed to sustainability. Over 60% of our products use recycled or sustainably sourced materials, and we use 100% recyclable packaging. We're working toward full carbon neutrality by 2026." },
  { q: "Do you price match?", a: "Yes! If you find an identical item cheaper at a verified competitor, contact us within 7 days of purchase and we'll match the price. The competitor must be an authorized retailer." },
];

// ─── ENHANCED NLP UTILITIES ────────────────────────────────────────────────────
const STOP_WORDS = new Set([
  "a","an","the","is","it","in","on","at","to","for","of","and","or","but",
  "with","my","your","our","do","does","did","can","could","would","should",
  "will","have","has","had","be","been","am","are","was","were","not","no",
  "i","you","we","they","he","she","this","that","these","those","what",
  "how","when","where","why","who","which","me","us","them","him","her",
  "if","so","just","about","also","up","out","from","there","here","get",
  "please","want","need","tell","know","help","like","would","may","got",
  "into","over","after","under","between","without","through","during"
]);

function tokenize(text) {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, " ")
    .split(/\s+/)
    .filter(w => w.length > 1 && !STOP_WORDS.has(w))
    .map(w => simpleStem(w));
}

function simpleStem(word) {
  if (word.length > 5 && word.endsWith("ing")) return word.slice(0, -3);
  if (word.length > 4 && word.endsWith("ed")) return word.slice(0, -2);
  if (word.length > 3 && word.endsWith("s")) return word.slice(0, -1);
  if (word.length > 4 && word.endsWith("ies")) return word.slice(0, -3) + "y";
  if (word.length > 4 && word.endsWith("es")) return word.slice(0, -2);
  return word;
}

const SYNONYMS = {
  "return": ["refund", "exchange", "send back", "returning"],
  "shipping": ["delivery", "shipment", "shipping cost", "deliver"],
  "payment": ["pay", "credit card", "debit card", "billing"],
  "order": ["purchase", "buy", "transaction", "cart"],
  "account": ["profile", "login", "sign in", "credentials"],
  "discount": ["coupon", "promo", "promotion", "sale"],
  "track": ["trace", "follow", "monitor", "status"],
  "damaged": ["broken", "defective", "faulty", "cracked"],
  "reset": ["change", "recover", "forgot", "update"],
  "security": ["safe", "secure", "encrypted", "protected"]
};

function expandWithSynonyms(tokens) {
  const expanded = [...tokens];
  tokens.forEach(token => {
    for (const [key, synonyms] of Object.entries(SYNONYMS)) {
      if (token.includes(key) || key.includes(token)) {
        synonyms.forEach(syn => {
          const synTokens = syn.split(/\s+/);
          expanded.push(...synTokens);
        });
      }
    }
  });
  return expanded;
}

function buildTfidf(corpus) {
  const N = corpus.length;
  const tfMatrix = corpus.map(doc => {
    let tokens = tokenize(doc);
    tokens = expandWithSynonyms(tokens);
    const freq = {};
    tokens.forEach(t => { freq[t] = (freq[t] || 0) + 1; });
    const total = tokens.length || 1;
    Object.keys(freq).forEach(k => { freq[k] /= total; });
    return { freq, tokens };
  });

  const df = {};
  tfMatrix.forEach(({ freq }) => {
    Object.keys(freq).forEach(t => { df[t] = (df[t] || 0) + 1; });
  });

  const idf = {};
  Object.keys(df).forEach(t => { idf[t] = Math.log((N + 1) / (df[t] + 1)) + 1; });

  const tfidfVecs = tfMatrix.map(({ freq }) => {
    const vec = {};
    Object.keys(freq).forEach(t => { vec[t] = freq[t] * (idf[t] || 0); });
    return vec;
  });

  return { tfidfVecs, idf };
}

function vecFromQuery(tokens, idf) {
  const expanded = expandWithSynonyms(tokens);
  const freq = {};
  expanded.forEach(t => { freq[t] = (freq[t] || 0) + 1; });
  const total = expanded.length || 1;
  const vec = {};
  Object.keys(freq).forEach(t => { vec[t] = (freq[t] / total) * (idf[t] || 0.1); });
  return vec;
}

function cosineSim(a, b) {
  const keys = new Set([...Object.keys(a), ...Object.keys(b)]);
  let dot = 0, magA = 0, magB = 0;
  keys.forEach(k => {
    const av = a[k] || 0, bv = b[k] || 0;
    dot += av * bv;
    magA += av * av;
    magB += bv * bv;
  });
  const denom = Math.sqrt(magA) * Math.sqrt(magB);
  return denom === 0 ? 0 : dot / denom;
}

const corpus = FAQ_DATA.map(f => f.q);
const { tfidfVecs, idf } = buildTfidf(corpus);

function findBestMatch(query) {
  const tokens = tokenize(query);
  if (tokens.length === 0) return { faq: null, score: 0 };
  const qVec = vecFromQuery(tokens, idf);
  let best = -1, bestIdx = -1;
  tfidfVecs.forEach((vec, i) => {
    const sim = cosineSim(qVec, vec);
    if (sim > best) { best = sim; bestIdx = i; }
  });
  return { faq: FAQ_DATA[bestIdx], score: best };
}

const SUGGESTIONS = [
  "What is your return policy?",
  "How do I track my order?",
  "Do you offer free shipping?",
  "What payment methods do you accept?",
  "How do I reset my password?",
];

// ─── MAIN COMPONENT ────────────────────────────────────────────────────────────
function FAQChatbot() {
  const [messages, setMessages] = useState([
    {
      role: "bot",
      text: "Hi there! 👋 I'm your FAQ assistant. Ask me anything about orders, shipping, returns, payments, or your account.",
      time: new Date(),
    }
  ]);
  const [input, setInput] = useState("");
  const [typing, setTyping] = useState(false);
  const bottomRef = useRef(null);
  const inputRef = useRef(null);
  const abortControllerRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, typing]);

  useEffect(() => {
    inputRef.current?.focus();
  }, []);

  function formatTime(date) {
    return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  }

  const getFollowUpSuggestions = useCallback((lastBotMessage) => {
    if (!lastBotMessage?.matched) return SUGGESTIONS.slice(0, 3);
    
    const matchedQ = lastBotMessage.matched.toLowerCase();
    if (matchedQ.includes("return")) {
      return ["How long does a refund take?", "Can I return sale items?"];
    }
    if (matchedQ.includes("track")) {
      return ["My tracking number isn't working", "Do you ship to PO boxes?"];
    }
    if (matchedQ.includes("shipping")) {
      return ["Do you ship internationally?", "Can I get overnight shipping?"];
    }
    if (matchedQ.includes("payment")) {
      return ["Is PayPal accepted?", "Do you offer payment plans?"];
    }
    if (matchedQ.includes("password")) {
      return ["I didn't get the reset email", "How do I change my email?"];
    }
    return SUGGESTIONS.slice(0, 3);
  }, []);

  const sendMessage = useCallback(async (text) => {
    const trimmed = text.trim();
    if (!trimmed) return;
    
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
    }
    
    setInput("");
    const userMsg = { role: "user", text: trimmed, time: new Date() };
    setMessages(prev => [...prev, userMsg]);
    setTyping(true);

    abortControllerRef.current = new AbortController();
    
    try {
      await new Promise((resolve, reject) => {
        const timeout = setTimeout(resolve, 600 + Math.random() * 300);
        abortControllerRef.current.signal.addEventListener("abort", () => {
          clearTimeout(timeout);
          reject(new Error("Aborted"));
        });
      });
      
      const { faq, score } = findBestMatch(trimmed);
      let reply;
      let matched = null;
      
      if (!faq || score < 0.05) {
        reply = "I'm sorry, I couldn't find a relevant answer for that. Try rephrasing, or contact our support team at support@shop.com — they're available 24/7.";
      } else if (score < 0.15) {
        reply = `I found something that might be related:\n\n**${faq.q}**\n\n${faq.a}`;
        matched = faq.q;
      } else {
        reply = faq.a;
        matched = faq.q;
      }
      
      setTyping(false);
      const botMsg = { role: "bot", text: reply, matched, score, time: new Date() };
      setMessages(prev => [...prev, botMsg]);
    } catch (error) {
      if (error.message !== "Aborted") {
        setTyping(false);
        setMessages(prev => [...prev, { 
          role: "bot", 
          text: "Sorry, something went wrong. Please try again.", 
          time: new Date() 
        }]);
      }
    }
  }, []);

  function handleKey(e) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage(input);
    }
  }

  const lastBotMessage = useMemo(() => {
    for (let i = messages.length - 1; i >= 0; i--) {
      if (messages[i].role === "bot") return messages[i];
    }
    return null;
  }, [messages]);

  const suggestions = useMemo(() => {
    if (messages.length < 3) return SUGGESTIONS;
    return getFollowUpSuggestions(lastBotMessage);
  }, [messages.length, lastBotMessage, getFollowUpSuggestions]);

  return (
    <div style={{ 
      fontFamily: "system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif", 
      maxWidth: 680, 
      margin: "0 auto", 
      display: "flex", 
      flexDirection: "column", 
      height: "min(650px, 90vh)",
      boxShadow: "0 8px 30px rgba(0,0,0,0.12)",
      borderRadius: 20,
      background: "white"
    }}>
      <div style={{ 
        padding: "16px 20px", 
        borderBottom: "1px solid #e9ecef", 
        display: "flex", 
        alignItems: "center", 
        gap: 12, 
        background: "#ffffff", 
        borderRadius: "20px 20px 0 0"
      }}>
        <div style={{ 
          width: 40, 
          height: 40, 
          borderRadius: "50%", 
          background: "#4361ee", 
          display: "flex", 
          alignItems: "center", 
          justifyContent: "center",
          boxShadow: "0 2px 8px rgba(67,97,238,0.3)"
        }}>
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="white" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
            <rect x="3" y="11" width="18" height="10" rx="2" />
            <circle cx="12" cy="16" r="1" />
            <path d="M8 11V7a4 4 0 0 1 8 0v4" />
          </svg>
        </div>
        <div>
          <p style={{ margin: 0, fontSize: 16, fontWeight: 600, color: "#212529" }}>FAQ Assistant</p>
          <p style={{ margin: 0, fontSize: 12, color: "#20c997" }}>● Ready to help</p>
        </div>
        <div style={{ marginLeft: "auto", fontSize: 11, color: "#868e96", background: "#f8f9fa", padding: "4px 10px", borderRadius: 20 }}>
          {FAQ_DATA.length} topics
        </div>
      </div>

      <div style={{ 
        flex: 1, 
        overflowY: "auto", 
        padding: "20px", 
        display: "flex", 
        flexDirection: "column", 
        gap: 16, 
        background: "#f8f9fa"
      }}>
        {messages.map((msg, i) => (
          <div key={i} style={{ 
            display: "flex", 
            flexDirection: "column", 
            alignItems: msg.role === "user" ? "flex-end" : "flex-start",
            maxWidth: "85%",
            alignSelf: msg.role === "user" ? "flex-end" : "flex-start"
          }}>
            <div style={{
              padding: "10px 16px",
              borderRadius: msg.role === "user" ? "18px 18px 4px 18px" : "18px 18px 18px 4px",
              background: msg.role === "user" ? "#4361ee" : "#ffffff",
              border: msg.role === "user" ? "none" : "1px solid #e9ecef",
              fontSize: 14,
              lineHeight: 1.5,
              color: msg.role === "user" ? "#ffffff" : "#212529",
              whiteSpace: "pre-wrap",
              wordBreak: "break-word",
              boxShadow: "0 1px 2px rgba(0,0,0,0.05)"
            }}>
              {msg.text.split(/\*\*(.+?)\*\*/).map((part, j) =>
                j % 2 === 1
                  ? <strong key={j} style={{ fontWeight: 600 }}>{part}</strong>
                  : <span key={j}>{part}</span>
              )}
              {msg.matched && msg.role === "bot" && (
                <div style={{ 
                  marginTop: 8, 
                  paddingTop: 8, 
                  borderTop: "1px solid #e9ecef", 
                  fontSize: 10, 
                  color: "#6c757d",
                  display: "flex",
                  alignItems: "center",
                  gap: 4
                }}>
                  <span>🔍</span>
                  <span>Matched: "{msg.matched}" · Score: {Math.round(msg.score * 100)}%</span>
                </div>
              )}
            </div>
            <span style={{ fontSize: 10, color: "#adb5bd", marginTop: 4, padding: "0 6px" }}>{formatTime(msg.time)}</span>
          </div>
        ))}

        {typing && (
          <div style={{ display: "flex", alignItems: "flex-start" }}>
            <div style={{ 
              padding: "12px 18px", 
              borderRadius: "18px 18px 18px 4px", 
              background: "#ffffff", 
              border: "1px solid #e9ecef", 
              display: "flex", 
              gap: 6, 
              alignItems: "center" 
            }}>
              {[0, 1, 2].map(d => (
                <div key={d} style={{ 
                  width: 8, 
                  height: 8, 
                  borderRadius: "50%", 
                  background: "#adb5bd", 
                  animation: `bounce 1.4s ${d * 0.16}s infinite ease-in-out` 
                }}></div>
              ))}
            </div>
          </div>
        )}
        <div ref={bottomRef} />
      </div>

      <div style={{ 
        padding: "10px 16px", 
        background: "#ffffff", 
        borderTop: "1px solid #e9ecef", 
        display: "flex", 
        gap: 8, 
        flexWrap: "wrap",
        borderBottom: "1px solid #e9ecef"
      }}>
        {suggestions.map((s, i) => (
          <button 
            key={i} 
            onClick={() => sendMessage(s)} 
            style={{ 
              fontSize: 12, 
              padding: "6px 14px", 
              borderRadius: 20, 
              background: "#f8f9fa", 
              border: "1px solid #dee2e6", 
              color: "#495057", 
              cursor: "pointer", 
              whiteSpace: "nowrap",
              transition: "all 0.2s",
              fontWeight: 500
            }}
            onMouseEnter={e => { e.currentTarget.style.background = "#e9ecef"; e.currentTarget.style.borderColor = "#ced4da"; }}
            onMouseLeave={e => { e.currentTarget.style.background = "#f8f9fa"; e.currentTarget.style.borderColor = "#dee2e6"; }}
          >
            {s}
          </button>
        ))}
      </div>

      <div style={{ 
        padding: "12px 16px", 
        background: "#ffffff", 
        borderRadius: "0 0 20px 20px", 
        display: "flex", 
        gap: 10, 
        alignItems: "flex-end" 
      }}>
        <textarea
          ref={inputRef}
          rows={1}
          value={input}
          onChange={e => setInput(e.target.value)}
          onKeyDown={handleKey}
          placeholder="Ask a question about orders, shipping, returns..."
          style={{ 
            flex: 1, 
            resize: "none", 
            fontSize: 14, 
            padding: "10px 14px", 
            borderRadius: 24, 
            border: "1px solid #dee2e6", 
            background: "#f8f9fa", 
            color: "#212529", 
            lineHeight: 1.4, 
            outline: "none", 
            fontFamily: "inherit",
            maxHeight: 100,
            overflowY: "auto",
            transition: "border-color 0.2s"
          }}
          onFocus={e => e.currentTarget.style.borderColor = "#4361ee"}
          onBlur={e => e.currentTarget.style.borderColor = "#dee2e6"}
        />
        <button
          onClick={() => sendMessage(input)}
          disabled={!input.trim() || typing}
          aria-label="Send message"
          style={{ 
            width: 42, 
            height: 42, 
            borderRadius: "50%", 
            background: input.trim() && !typing ? "#4361ee" : "#e9ecef", 
            border: "none", 
            cursor: input.trim() && !typing ? "pointer" : "not-allowed", 
            display: "flex", 
            alignItems: "center", 
            justifyContent: "center", 
            flexShrink: 0, 
            transition: "background 0.2s",
            boxShadow: input.trim() && !typing ? "0 2px 8px rgba(67,97,238,0.3)" : "none"
          }}>
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke={input.trim() && !typing ? "white" : "#adb5bd"} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
            <line x1="22" y1="2" x2="11" y2="13" />
            <polygon points="22 2 15 22 11 13 2 9 22 2" />
          </svg>
        </button>
      </div>

      <style>{`
        @keyframes bounce {
          0%, 80%, 100% { transform: translateY(0); opacity: 0.6; }
          40% { transform: translateY(-6px); opacity: 1; }
        }
        textarea:focus {
          border-color: #4361ee !important;
          background: #ffffff !important;
        }
        ::-webkit-scrollbar {
          width: 6px;
        }
        ::-webkit-scrollbar-track {
          background: #f1f1f1;
          border-radius: 3px;
        }
        ::-webkit-scrollbar-thumb {
          background: #cbd5e1;
          border-radius: 3px;
        }
        ::-webkit-scrollbar-thumb:hover {
          background: #94a3b8;
        }
      `}</style>
    </div>
  );
}

export default FAQChatbot