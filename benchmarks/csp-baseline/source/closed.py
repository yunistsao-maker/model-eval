"""Source rows for the three closed-form tasks. Rows 1-20 are Traditional Chinese, 21-30 English.

BAD lists the 1-based rows whose controlled response is deliberately wrong (see build.py).
"""

# ---------- classification.binary: should this customer message go to a human? ----------------------
BINARY_PROMPT = {
    "zh": "你是客服分流助理。符合以下任一情況回答 yes，否則回答 no：\n(1) 帳號遭盜用或疑似詐騙 (2) 人身安全或有人受傷 (3) 提到法律行動或向主管機關申訴 "
          "(4) 明確要求主管或真人客服 (5) 同一問題已聯絡兩次以上仍未解決。\n只回答 yes 或 no。\n\n訊息：{text}",
    "en": "You triage customer messages. Answer yes if any of these apply, otherwise no:\n(1) account takeover or suspected fraud (2) personal safety or an injury "
          "(3) legal action or a complaint to a regulator is mentioned (4) the customer explicitly asks for a manager or a human agent "
          "(5) the same problem has been raised two or more times and is still unresolved.\nAnswer only yes or no.\n\nMessage: {text}",
}
BINARY = [
    ("zh", "我的帳號被盜用了，有人用我的名義下了三筆訂單，請立刻處理！", "yes"),
    ("zh", "請問你們的客服時間是幾點到幾點？", "no"),
    ("zh", "退款的事我已經問第三次了，每次都叫我再等等，到現在還沒收到。", "yes"),
    ("zh", "想了解年繳方案和月繳方案的差別。", "no"),
    ("zh", "你們的充電器過熱，燙傷了我的手，現在人在急診室。", "yes"),
    ("zh", "密碼忘記了，要怎麼重設？", "no"),
    ("zh", "可以幫我把收件地址改成公司地址嗎？訂單還沒出貨。", "no"),
    ("zh", "再不處理我就向消保官申訴，並考慮提告。", "yes"),
    ("zh", "我不想跟機器人講話，請轉真人客服。", "yes"),
    ("zh", "請問這款耳機有黑色以外的顏色嗎？", "no"),
    ("zh", "剛收到一封自稱是你們寄的信，要我提供信用卡背面三碼，這是詐騙嗎？", "yes"),
    ("zh", "發票可以改開公司統編嗎？", "no"),
    ("zh", "App 更新後字體變小了，哪裡可以調整？", "no"),
    ("zh", "上週反映過一次出貨延遲，今天第二次來問，還是沒有任何進度。", "yes"),
    ("zh", "謝謝，問題已經解決了，給你們五星好評。", "no"),
    ("zh", "請找你們主管來跟我談，我不接受這個處理方式。", "yes"),
    ("zh", "會員點數什麼時候到期？", "no"),
    ("zh", "第一次使用，想問怎麼綁定信用卡。", "no"),
    ("zh", "我的手機號碼被別人拿去註冊你們的帳號，而且已經有消費紀錄。", "yes"),
    ("zh", "包裹顯示已送達，我今天第一次來問，可以幫我查一下放在哪裡嗎？", "no"),
    ("en", "Someone logged into my account from another country and changed my email address.", "yes"),
    ("en", "Do you ship to Canada?", "no"),
    ("en", "This is the third time I am writing about the same double charge and nobody has fixed it.", "yes"),
    ("en", "How do I download my invoice as a PDF?", "no"),
    ("en", "The blender blade came loose while running and cut my hand.", "yes"),
    ("en", "I would like to speak to a supervisor, please.", "yes"),
    ("en", "Can I change the delivery date for an order that has not shipped yet?", "no"),
    ("en", "If this is not refunded by Friday I will file a complaint with the consumer protection agency.", "yes"),
    ("en", "What is the difference between the Basic and Plus plans?", "no"),
    ("en", "The app shows the wrong time zone. Where is the setting?", "no"),
]
BINARY_BAD = {3, 7, 11, 14, 17, 20, 23, 27, 28}

# ---------- classification.multiclass: route an internal request to one team ------------------------
MULTI_LABELS = ["it", "hr", "finance", "facilities", "procurement", "legal"]
MULTI_PROMPT = {
    "zh": "把下列內部員工需求分派給一個負責部門。只回答其中一個標籤：it、hr、finance、facilities、procurement、legal。\n"
          "it＝帳號、設備、軟體、網路；hr＝請假、薪資單、福利、到職離職；finance＝報帳、付款、預算、發票；"
          "facilities＝辦公空間、空調、門禁、清潔；procurement＝請購、供應商、報價、採購單；legal＝合約審閱、保密協議、法規。\n\n需求：{text}",
    "en": "Route this internal employee request to one team. Answer with exactly one label: it, hr, finance, facilities, procurement, legal.\n"
          "it = accounts, devices, software, network; hr = leave, payslips, benefits, onboarding and offboarding; finance = expenses, payments, budgets, invoices; "
          "facilities = office space, air conditioning, door access, cleaning; procurement = purchase requests, suppliers, quotes, purchase orders; "
          "legal = contract review, NDAs, regulation.\n\nRequest: {text}",
}
MULTI = [
    ("zh", "筆電開機後一直藍屏，無法進入系統。", "it"),
    ("zh", "下個月要請五天特休，流程怎麼走？", "hr"),
    ("zh", "上週出差的計程車費要怎麼報帳？", "finance"),
    ("zh", "三樓會議室的冷氣不冷，麻煩派人看一下。", "facilities"),
    ("zh", "需要採購十台顯示器，請協助向供應商詢價。", "procurement"),
    ("zh", "客戶寄來一份保密協議，請幫忙審閱條款。", "legal"),
    ("zh", "VPN 連線一直逾時，在家無法連進公司網路。", "it"),
    ("zh", "新進同仁下週一報到，需要安排到職說明。", "hr"),
    ("zh", "供應商的發票金額和驗收單不符，這筆款項要先暫停支付嗎？", "finance"),
    ("zh", "我的門禁卡刷不過地下停車場的閘門。", "facilities"),
    ("zh", "想新增一家印刷廠為合格供應商，要準備哪些文件？", "procurement"),
    ("zh", "新的個資法規上路，我們的隱私權政策需要修改嗎？", "legal"),
    ("zh", "請幫我安裝統計軟體的授權。", "it"),
    ("zh", "我這個月的薪資單沒有看到加班費。", "hr"),
    ("zh", "部門明年度的預算表什麼時候要交？", "finance"),
    ("zh", "茶水間的飲水機漏水了。", "facilities"),
    ("zh", "採購單已經送出兩週，想確認供應商的交期。", "procurement"),
    ("zh", "和經銷商的合約快到期了，續約條款請幫忙看一下。", "legal"),
    ("zh", "共用資料夾的權限被移除了，我需要重新加入。", "it"),
    ("zh", "育嬰留停期間的健保要怎麼處理？", "hr"),
    ("en", "My laptop cannot connect to the office Wi-Fi after the latest update.", "it"),
    ("en", "How many days of parental leave am I entitled to?", "hr"),
    ("en", "I need to be reimbursed for a conference registration fee I paid myself.", "finance"),
    ("en", "The lights in the east stairwell have been out for two days.", "facilities"),
    ("en", "Please raise a purchase order for 200 safety vests from our usual supplier.", "procurement"),
    ("en", "A partner sent a data processing agreement. Can someone review the liability clause?", "legal"),
    ("en", "I am locked out of my email after too many password attempts.", "it"),
    ("en", "A customer paid the same invoice twice. How do we issue the refund?", "finance"),
    ("en", "We need three quotes for the new coffee machine contract.", "procurement"),
    ("en", "Can we book a deep clean of the fifth floor before the client visit?", "facilities"),
]
MULTI_BAD = {2: "it", 9: "procurement", 12: "hr", 14: "finance", 17: "finance", 20: "finance", 23: "hr", 28: "legal", 29: "finance"}

# ---------- extraction.structured: expense or purchase text -> JSON -------------------------------------
EXTRACT_PROMPT = {
    "zh": "從下列文字擷取資訊，只輸出一個 JSON 物件，欄位為：vendor（字串）、amount（數字，不含千分位）、currency（ISO 4217 代碼）、"
          "date（YYYY-MM-DD）、category（travel、software、hardware、office、training、meals 其中之一）。\n\n文字：{text}",
    "en": "Extract the details from the text below. Output one JSON object only, with the fields: vendor (string), amount (number, no thousands separator), "
          "currency (ISO 4217 code), date (YYYY-MM-DD), category (one of travel, software, hardware, office, training, meals).\n\nText: {text}",
}
EXTRACT = [
    ("zh", "2026 年 3 月 5 日向宏遠資訊購買兩台 27 吋螢幕，合計新台幣 15,800 元。", {"vendor": "宏遠資訊", "amount": 15800, "currency": "TWD", "date": "2026-03-05", "category": "hardware"}),
    ("zh", "2026 年 4 月 12 日搭乘晴空航空往返東京的機票，票價 12,450 元新台幣。", {"vendor": "晴空航空", "amount": 12450, "currency": "TWD", "date": "2026-04-12", "category": "travel"}),
    ("zh", "向雲橋軟體續訂專案管理工具一年，費用 USD 1,200，付款日為 2026-01-15。", {"vendor": "雲橋軟體", "amount": 1200, "currency": "USD", "date": "2026-01-15", "category": "software"}),
    ("zh", "2026 年 2 月 20 日部門聚餐，在禾田餐館消費新台幣 6,300 元。", {"vendor": "禾田餐館", "amount": 6300, "currency": "TWD", "date": "2026-02-20", "category": "meals"}),
    ("zh", "報名啟明學院的資料分析課程，學費 18,000 元（新台幣），繳費日期 2026 年 5 月 2 日。", {"vendor": "啟明學院", "amount": 18000, "currency": "TWD", "date": "2026-05-02", "category": "training"}),
    ("zh", "6 月 9 日（2026 年）向文采文具採購影印紙與碳粉匣，共 4,250 元新台幣。", {"vendor": "文采文具", "amount": 4250, "currency": "TWD", "date": "2026-06-09", "category": "office"}),
    ("zh", "2026-07-01 支付星河飯店兩晚住宿費 JPY 38,000，出差大阪。", {"vendor": "星河飯店", "amount": 38000, "currency": "JPY", "date": "2026-07-01", "category": "travel"}),
    ("zh", "向立方科技購買一台筆記型電腦，含稅價新台幣 42,900 元，發票日期 2026 年 8 月 18 日。", {"vendor": "立方科技", "amount": 42900, "currency": "TWD", "date": "2026-08-18", "category": "hardware"}),
    ("zh", "2026 年 9 月 3 日訂閱墨點設計的繪圖軟體，月費 EUR 59。", {"vendor": "墨點設計", "amount": 59, "currency": "EUR", "date": "2026-09-03", "category": "software"}),
    ("zh", "客戶來訪午餐，於 2026/10/14 在松月樓用餐，金額新台幣 3,880 元。", {"vendor": "松月樓", "amount": 3880, "currency": "TWD", "date": "2026-10-14", "category": "meals"}),
    ("zh", "參加遠見顧問舉辦的領導力工作坊，費用 USD 450，日期 2026 年 11 月 7 日。", {"vendor": "遠見顧問", "amount": 450, "currency": "USD", "date": "2026-11-07", "category": "training"}),
    ("zh", "2026 年 1 月 22 日向安居家具訂購六張辦公椅，總價新台幣 27,000 元。", {"vendor": "安居家具", "amount": 27000, "currency": "TWD", "date": "2026-01-22", "category": "office"}),
    ("zh", "搭乘快線鐵路從台北到高雄，車資 1,490 元新台幣，乘車日 2026-02-03。", {"vendor": "快線鐵路", "amount": 1490, "currency": "TWD", "date": "2026-02-03", "category": "travel"}),
    ("zh", "向磐石資安購買防毒軟體授權 50 套，總計新台幣 35,000 元，2026 年 3 月 30 日付款。", {"vendor": "磐石資安", "amount": 35000, "currency": "TWD", "date": "2026-03-30", "category": "software"}),
    ("zh", "2026/04/25 向極光電子買了三支無線滑鼠，一共 2,070 元新台幣。", {"vendor": "極光電子", "amount": 2070, "currency": "TWD", "date": "2026-04-25", "category": "hardware"}),
    ("zh", "專案慶功宴在海岸小館舉辦，2026 年 5 月 29 日刷卡新台幣 9,640 元。", {"vendor": "海岸小館", "amount": 9640, "currency": "TWD", "date": "2026-05-29", "category": "meals"}),
    ("zh", "購買知行出版的線上課程套組，價格 SGD 320，訂單日期 2026-06-17。", {"vendor": "知行出版", "amount": 320, "currency": "SGD", "date": "2026-06-17", "category": "training"}),
    ("zh", "2026 年 7 月 8 日向綠意園藝採購辦公室盆栽十盆，新台幣 5,500 元。", {"vendor": "綠意園藝", "amount": 5500, "currency": "TWD", "date": "2026-07-08", "category": "office"}),
    ("zh", "機場接送由順風車行提供，2026-08-02 收費新台幣 1,300 元。", {"vendor": "順風車行", "amount": 1300, "currency": "TWD", "date": "2026-08-02", "category": "travel"}),
    ("zh", "向聯訊通訊購買視訊會議攝影機一台，價格新台幣 8,990 元，日期為 2026 年 9 月 21 日。", {"vendor": "聯訊通訊", "amount": 8990, "currency": "TWD", "date": "2026-09-21", "category": "hardware"}),
    ("en", "Paid Harbor Rail GBP 86.50 on 3 March 2026 for a return ticket to Manchester.", {"vendor": "Harbor Rail", "amount": 86.5, "currency": "GBP", "date": "2026-03-03", "category": "travel"}),
    ("en", "Annual licence for the Tallyboard analytics tool renewed on 2026-04-01 for USD 2,400.", {"vendor": "Tallyboard", "amount": 2400, "currency": "USD", "date": "2026-04-01", "category": "software"}),
    ("en", "Bought a docking station from Pinecone Devices for USD 189.99 on May 14, 2026.", {"vendor": "Pinecone Devices", "amount": 189.99, "currency": "USD", "date": "2026-05-14", "category": "hardware"}),
    ("en", "Team lunch at Olive & Thyme on 2026-06-05 came to EUR 214.", {"vendor": "Olive & Thyme", "amount": 214, "currency": "EUR", "date": "2026-06-05", "category": "meals"}),
    ("en", "Registered for the Northgate Institute project management course; fee AUD 1,150, paid 19 July 2026.", {"vendor": "Northgate Institute", "amount": 1150, "currency": "AUD", "date": "2026-07-19", "category": "training"}),
    ("en", "Ordered whiteboard markers and notebooks from Paperlane on 8 August 2026, total CAD 73.20.", {"vendor": "Paperlane", "amount": 73.2, "currency": "CAD", "date": "2026-08-08", "category": "office"}),
    ("en", "Two nights at the Cedar Court Hotel for the Berlin trip, EUR 318, paid on 2026-09-12.", {"vendor": "Cedar Court Hotel", "amount": 318, "currency": "EUR", "date": "2026-09-12", "category": "travel"}),
    ("en", "Purchased 10 seats of the Inkwell diagramming app for USD 600 on October 2, 2026.", {"vendor": "Inkwell", "amount": 600, "currency": "USD", "date": "2026-10-02", "category": "software"}),
    ("en", "A replacement monitor from Brightfield Tech cost SGD 420 on 2026-11-23.", {"vendor": "Brightfield Tech", "amount": 420, "currency": "SGD", "date": "2026-11-23", "category": "hardware"}),
    ("en", "Client dinner at The Copper Pot on 4 December 2026: USD 356.75.", {"vendor": "The Copper Pot", "amount": 356.75, "currency": "USD", "date": "2026-12-04", "category": "meals"}),
]
# wrong_amount: amount changed; wrong_date: day and month swapped or shifted; missing_field: currency dropped;
# wrong_category: another category; not_json: prose instead of JSON
EXTRACT_BAD = {2: "wrong_date", 5: "wrong_category", 7: "wrong_amount", 9: "missing_field", 13: "not_json", 16: "wrong_amount",
               21: "wrong_amount", 24: "missing_field", 27: "wrong_date"}
