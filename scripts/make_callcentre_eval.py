"""Build synthetic customer-care call audio for evaluation.

The product is used by a customer-care team, so the eval set has to look like calls:
two speakers (agent + customer), narrowband telephony audio, order IDs and phone
numbers read as digit strings, amounts, dates, and the code-mixing that Indian call
centres actually produce (Tanglish / Hinglish).

This synthesises audio with Microsoft Edge TTS (dev-time only: no customer audio ever
leaves the machine, and the text is invented). Each clip is then degraded to an 8 kHz
telephone channel. Output: eval/audio/{id}.wav, eval/references/{id}.txt and a manifest
with the entity list used for entity-recall scoring.

Usage:
    python scripts/make_callcentre_eval.py                 # all five conditions
    python scripts/make_callcentre_eval.py --scenarios 6
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# numpy is imported inside the helpers so the script can be linted without it
import numpy as np  # noqa: E402

# Voices: distinct agent/customer pairs per language so the two speakers differ.
VOICES = {
    "en": ("en-IN-PrabhatNeural", "en-IN-NeerjaNeural"),
    "ta": ("ta-IN-ValluvarNeural", "ta-IN-PallaviNeural"),
    "hi": ("hi-IN-MadhurNeural", "hi-IN-SwaraNeural"),
    # mixed calls: agent in Indian English, customer in the other language
    "en+ta": ("en-IN-NeerjaNeural", "ta-IN-PallaviNeural"),
    "en+hi": ("en-IN-PrabhatNeural", "hi-IN-SwaraNeural"),
}

# Each scenario is a list of (speaker, text) turns. "A" = agent, "C" = customer.
# Entities that a call-centre transcript must get right, spoken digit by digit
# (order ID, phone number, pin code, ticket, booking reference).
# `soft_entities` are caller-critical too but spoken as prose ("one thousand four hundred and
# ninety nine") or spelled as letters ("R D 5 5 2 0 1 4"), so they are reported separately
# rather than scored as digit recall.
SCENARIOS: list[dict] = [
    {
        "key": "order_status",
        "entities": ["4729138", "600042", "9840012345"],
        "en": [
            ("A", "Thank you for calling Bright Retail support. My name is Priya. How may I help you today?"),
            ("C", "Hi, I placed an order last Tuesday and I still have not received it. The order ID is 4 7 2 9 1 3 8."),
            ("A", "Let me check that for you. I can see order 4 7 2 9 1 3 8 was dispatched on the nineteenth and it is at the local hub."),
            ("C", "Okay, and can you confirm the delivery address ending with pin code 6 0 0 0 4 2?"),
            ("A", "Yes, the pin code on the order is 6 0 0 0 4 2 and delivery is expected tomorrow before six in the evening."),
            ("C", "Perfect, thank you. My number is 9 8 4 0 0 1 2 3 4 5 if the driver needs to call."),
        ],
        "ta": [
            ("A", "பிரைட் ரீட்டெயில் உதவி மையத்திற்கு அழைத்ததற்கு நன்றி. நான் பிரியா பேசுகிறேன். என்ன உதவி வேண்டும்?"),
            ("C", "நான் கடந்த செவ்வாய்க்கிழமை ஒரு ஆர்டர் போட்டேன், இன்னும் வரவில்லை. ஆர்டர் எண் 4 7 2 9 1 3 8."),
            ("A", "சரி, நான் பார்க்கிறேன். ஆர்டர் 4 7 2 9 1 3 8 பத்தொன்பதாம் தேதி அனுப்பப்பட்டது, இப்போது உள்ளூர் மையத்தில் உள்ளது."),
            ("C", "சரி, டெலிவரி முகவரி 6 0 0 0 4 2 என்ற பின்கோடில் முடிகிறதா?"),
            ("A", "ஆம், பின்கோடு 6 0 0 0 4 2. நாளை மாலை ஆறு மணிக்கு முன் டெலிவரி இருக்கும்."),
            ("C", "நன்றி. டிரைவர் அழைக்க வேண்டும் என்றால் என் எண் 9 8 4 0 0 1 2 3 4 5."),
        ],
        "hi": [
            ("A", "ब्राइट रिटेल सहायता केंद्र पर कॉल करने के लिए धन्यवाद। मैं प्रिया बोल रही हूँ। क्या सहायता चाहिए?"),
            ("C", "मैंने पिछले मंगलवार एक ऑर्डर किया था, अभी तक नहीं आया। ऑर्डर आईडी 4 7 2 9 1 3 8 है।"),
            ("A", "ठीक है, मैं देख रही हूँ। ऑर्डर 4 7 2 9 1 3 8 उन्नीस तारीख को भेजा गया था और अब स्थानीय हब में है।"),
            ("C", "ठीक है, डिलीवरी पता पिन कोड 6 0 0 0 4 2 पर खत्म होता है ना?"),
            ("A", "हाँ, पिन कोड 6 0 0 0 4 2 है और डिलीवरी कल शाम छह बजे से पहले होनी चाहिए।"),
            ("C", "धन्यवाद। ड्राइवर को कॉल करना हो तो मेरा नंबर 9 8 4 0 0 1 2 3 4 5 है।"),
        ],
        "en+ta": [
            ("A", "Thank you for calling Bright Retail support. My name is Priya. How may I help you?"),
            ("C", "நான் ஒரு order போட்டேன், ஆனால் இன்னும் delivery ஆகல. Order ID 4 7 2 9 1 3 8."),
            ("A", "Let me check. I can see order 4 7 2 9 1 3 8 was dispatched on the nineteenth, it is at the local hub now."),
            ("C", "சரி, address pin code 6 0 0 0 4 2 தானே?"),
            ("A", "Yes, pin code 6 0 0 0 4 2, delivery is expected tomorrow before six."),
            ("C", "Okay thank you. Driver call பண்ணணும்னா என் number 9 8 4 0 0 1 2 3 4 5."),
        ],
        "en+hi": [
            ("A", "Thank you for calling Bright Retail support. My name is Priya. How may I help you today?"),
            ("C", "मैंने एक order किया था, लेकिन delivery अभी तक नहीं हुई। Order ID 4 7 2 9 1 3 8 है।"),
            ("A", "Let me check. Order 4 7 2 9 1 3 8 was dispatched on the nineteenth and it is at the local hub."),
            ("C", "ठीक है, address pin code 6 0 0 0 4 2 है ना?"),
            ("A", "Yes, pin code 6 0 0 0 4 2, delivery should happen tomorrow before six in the evening."),
            ("C", " Thank you. Driver को call करना हो तो मेरा number 9 8 4 0 0 1 2 3 4 5 है।"),
        ],
    },
    {
        "key": "refund",
        "entities": [],
        "soft_entities": ["1499", "RD552014", "12"],
        "en": [
            ("A", "Bright Retail support, this is Arjun. How can I help?"),
            ("C", "I returned a pair of shoes last week and I have not got my refund yet."),
            ("A", "I am sorry about that. Can you share the return reference?"),
            ("C", "Yes, the return reference is R D 5 5 2 0 1 4."),
            ("A", "Thank you. The refund of one thousand four hundred and ninety nine rupees was approved and it should reach your account in twelve working days."),
            ("C", "Twelve working days is too long. Can you expedite it?"),
            ("A", "I have raised a priority request. You will get a confirmation message on your registered number."),
        ],
        "ta": [
            ("A", "பிரைட் ரீட்டெயில் உதவி மையம், நான் அர்ஜுன் பேசுகிறேன். என்ன உதவி?"),
            ("C", "கடந்த வாரம் ஒரு ஷூ திருப்பி கொடுத்தேன், இன்னும் பணம் வரவில்லை."),
            ("A", "மன்னிக்கவும். ரிட்டர்ன் ரெஃபரன்ஸ் எண் சொல்ல முடியுமா?"),
            ("C", "ஆம், ரெஃபரன்ஸ் எண் R D 5 5 2 0 1 4."),
            ("A", "நன்றி. ஆயிரத்து நானூற்று தொண்ணூற்று ஒன்பது ரூபாய் திரும்பப் பெற அனுமதிக்கப்பட்டது, பன்னிரண்டு வேலை நாட்களில் உங்கள் கணக்கில் வரும்."),
            ("C", "பன்னிரண்டு நாட்கள் ரொம்ப அதிகம். சீக்கிரம் முடியுமா?"),
            ("A", "நான் முன்னுரிமை கோரிக்கை பதிவு செய்துள்ளேன். பதிவு செய்யப்பட்ட எண்ணுக்கு உறுதிப்படுத்தல் செய்தி வரும்."),
        ],
        "hi": [
            ("A", "ब्राइट रिटेल सहायता, मैं अर्जुन बोल रहा हूँ। क्या सहायता कर सकता हूँ?"),
            ("C", "मैंने पिछले हफ्ते जूते वापस किए थे, अभी तक पैसे नहीं आए।"),
            ("A", "माफ कीजिए। रिटर्न रेफरेंस बता सकते हैं?"),
            ("C", "हाँ, रेफरेंस R D 5 5 2 0 1 4 है।"),
            ("A", "धन्यवाद। एक हजार चार सौ निन्यानवे रुपये का रिफंड मंजूर हो गया है और बारह कार्य दिवसों में खाते में आ जाएगा।"),
            ("C", "बारह दिन बहुत ज्यादा है। जल्दी हो सकता है?"),
            ("A", "मैंने प्राथमिकता अनुरोध दर्ज कर दिया है। पंजीकृत नंबर पर पुष्टि संदेश आएगा।"),
        ],
        "en+ta": [
            ("A", "Bright Retail support, this is Arjun. How can I help you?"),
            ("C", "நான் last week shoes return பண்ணேன், refund இன்னும் வரல."),
            ("A", "Sorry about that. Can you share the return reference?"),
            ("C", "Return reference R D 5 5 2 0 1 4."),
            ("A", "Thank you. Refund of one thousand four hundred and ninety nine rupees is approved, twelve working days ஆகும்."),
            ("C", "Twelve days ரொம்ப அதிகம். Expedite பண்ண முடியுமா?"),
            ("A", "I have raised a priority request, you will get a confirmation message on your registered number."),
        ],
        "en+hi": [
            ("A", "Bright Retail support, this is Arjun. How can I help you?"),
            ("C", "मैंने पिछले हफ्ते shoes return किए थे, refund अभी तक नहीं आया।"),
            ("A", "Sorry about that. Return reference बता दीजिए।"),
            ("C", "Return reference R D 5 5 2 0 1 4 है।"),
            ("A", "Thank you. One thousand four hundred and ninety nine rupees का refund approved है, twelve working days लगेंगे।"),
            ("C", "Twelve days बहुत ज्यादा है, expedite हो सकता है?"),
            ("A", "I have raised a priority request, confirmation message registered number पर आएगा।"),
        ],
    },
    {
        "key": "payment_failed",
        "entities": [],
        "soft_entities": ["2499", "31", "2026"],
        "en": [
            ("A", "Good evening, this is Kavya from Bright Retail billing. How may I assist?"),
            ("C", "My payment failed twice but the money was debited from my card."),
            ("A", "I understand. The amount was two thousand four hundred and ninety nine rupees, correct?"),
            ("C", "Yes, on the thirty first of March twenty twenty six."),
            ("A", "I can see both attempts. The bank declined the second one, so the amount will be reversed automatically within five to seven days."),
            ("C", "And my order is not confirmed yet?"),
            ("A", "That is right, the order will be created once the reversal is confirmed. I will send you the reference by message."),
        ],
        "ta": [
            ("A", "மாலை வணக்கம், பிரைட் ரீட்டெயில் பில்லிங் பிரிவில் கவ்யா பேசுகிறேன். என்ன உதவி?"),
            ("C", "என் பேமெண்ட் இரண்டு முறை தோல்வியானது, ஆனால் கார்டில் இருந்து பணம் போய்விட்டது."),
            ("A", "புரிகிறது. தொகை இரண்டாயிரத்து நானூற்று தொண்ணூற்று ஒன்பது ரூபாய், சரியா?"),
            ("C", "ஆம், மார்ச் முப்பத்தொன்றாம் தேதி இருபத்து ஆறாம் ஆண்டு."),
            ("A", "இரண்டு முயற்சிகளும் தெரிகிறது. வங்கி இரண்டாவதை நிராகரித்தது, அந்த பணம் ஐந்து முதல் ஏழு நாட்களில் தானாக திரும்ப வரும்."),
            ("C", "என் ஆர்டர் இன்னும் உறுதியாகவில்லையா?"),
            ("A", "சரி, திருப்பம் உறுதியான பிறகு ஆர்டர் உருவாகும். ரெஃபரன்ஸை செய்தி மூலம் அனுப்புகிறேன்."),
        ],
        "hi": [
            ("A", "शुभ संध्या, ब्राइट रिटेल बिलिंग से काव्या बोल रही हूँ। क्या सहायता कर सकती हूँ?"),
            ("C", "मेरा भुगतान दो बार विफल हुआ, लेकिन कार्ड से पैसे कट गए।"),
            ("A", "समझ गई। राशि दो हजार चार सौ निन्यानवे रुपये थी, सही है?"),
            ("C", "हाँ, इकतीस मार्च दो हज़ार छब्बीस को।"),
            ("A", "दोनों प्रयास दिख रहे हैं। बैंक ने दूसरा अस्वीकार किया, इसलिए राशि पांच से सात दिनों में स्वतः वापस आ जाएगी।"),
            ("C", "और मेरा ऑर्डर अभी कन्फर्म नहीं हुआ?"),
            ("A", "सही है, वापसी की पुष्टि के बाद ऑर्डर बनेगा। संदर्भ संदेश से भेज दूंगी।"),
        ],
        "en+ta": [
            ("A", "Good evening, this is Kavya from Bright Retail billing. How may I assist?"),
            ("C", "என் payment two times fail ஆச்சு, ஆனா card-ல இருந்து money போயிடுச்சு."),
            ("A", "I understand. Amount two thousand four hundred and ninety nine rupees, correct?"),
            ("C", "Yes, March thirty first, twenty twenty six."),
            ("A", "Both attempts are visible. Bank declined the second one, so amount will be reversed in five to seven days."),
            ("C", "அப்போ என் order confirm ஆகலையா?"),
            ("A", "That is right, order will be created once the reversal is confirmed. I will send the reference by message."),
        ],
        "en+hi": [
            ("A", "Good evening, this is Kavya from Bright Retail billing. How may I assist?"),
            ("C", "मेरा payment दो बार fail हुआ, लेकिन card से पैसे कट गए।"),
            ("A", "I understand. Amount two thousand four hundred and ninety nine rupees, correct?"),
            ("C", "हाँ, thirty first March, twenty twenty six."),
            ("A", "Both attempts are visible. Bank ने दूसरा decline किया, so amount five to seven days में reverse हो जाएगी।"),
            ("C", "तो मेरा order confirm नहीं हुआ?"),
            ("A", "That is right, reversal confirm होने के बाद order बनेगा। Reference message से भेज दूंगी।"),
        ],
    },
    {
        "key": "plan_change",
        "entities": ["7410"],
        "soft_entities": ["899", "15"],
        "en": [
            ("A", "Thank you for calling Bright Mobile. This is Ravi. How can I help you today?"),
            ("C", "I want to change my monthly plan to the eight hundred and ninety nine rupee plan."),
            ("A", "Sure. Your current plan renews on the fifteenth, so the change will apply from that date."),
            ("C", "Can I keep my existing number and the data rollover?"),
            ("A", "Yes, your number 7 4 1 0 remains the same and unused data rolls over for thirty days."),
            ("C", "Alright, please go ahead and send me the summary."),
            ("A", "Done. The plan change is scheduled and you will receive the summary shortly."),
        ],
        "ta": [
            ("A", "பிரைட் மொபைல் அழைத்ததற்கு நன்றி. நான் ரவி பேசுகிறேன். என்ன உதவி?"),
            ("C", "என் மாதாந்திர திட்டத்தை எண்ணூற்று தொண்ணூற்று ஒன்பது ரூபாய் திட்டத்திற்கு மாற்ற வேண்டும்."),
            ("A", "சரி. தற்போதைய திட்டம் பதினைந்தாம் தேதி புதுப்பிக்கப்படும், அன்றிலிருந்து மாற்றம் அமலுக்கு வரும்."),
            ("C", "என் எண் மற்றும் டேட்டா ரோல்ஓவர் அப்படியே இருக்குமா?"),
            ("A", "ஆம், உங்கள் எண் 7 4 1 0 அப்படியே இருக்கும், பயன்படுத்தாத டேட்டா முப்பது நாட்களுக்கு மாற்றப்படும்."),
            ("C", "சரி, தயவுசெய்து சுருக்கத்தை அனுப்புங்கள்."),
            ("A", "முடிந்தது. திட்ட மாற்றம் திட்டமிடப்பட்டுள்ளது, சுருக்கம் விரைவில் வரும்."),
        ],
        "hi": [
            ("A", "ब्राइट मोबाइल पर कॉल करने के लिए धन्यवाद। मैं रवि बोल रहा हूँ। क्या सहायता कर सकता हूँ?"),
            ("C", "मुझे अपना मासिक प्लान आठ सौ निन्यानवे रुपये वाले प्लान में बदलना है।"),
            ("A", "ठीक है। आपका वर्तमान प्लान पंद्रह तारीख को रिन्यू होता है, उसी दिन से बदलाव लागू होगा।"),
            ("C", "मेरा नंबर और डेटा रोलओवर वैसा ही रहेगा?"),
            ("A", "हाँ, आपका नंबर 7 4 1 0 वही रहेगा और बचा हुआ डेटा तीस दिनों तक रोल ओवर होगा।"),
            ("C", "ठीक है, कृपया सारांश भेज दीजिए।"),
            ("A", "हो गया। प्लान बदलाव निर्धारित है और सारांश जल्द ही मिलेगा।"),
        ],
        "en+ta": [
            ("A", "Thank you for calling Bright Mobile. This is Ravi. How can I help you today?"),
            ("C", "என் monthly plan-ஐ eight hundred and ninety nine rupees plan-க்கு மாத்தணும்."),
            ("A", "Sure. Current plan renews on the fifteenth, so the change applies from that date."),
            ("C", "என் number and data rollover அப்படியே இருக்குமா?"),
            ("A", "Yes, your number 7 4 1 0 stays the same and unused data rolls over for thirty days."),
            ("C", "சரி, summary அனுப்புங்க."),
            ("A", "Done, the plan change is scheduled and you will receive the summary shortly."),
        ],
        "en+hi": [
            ("A", "Thank you for calling Bright Mobile. This is Ravi. How can I help you today?"),
            ("C", "मेरा monthly plan eight hundred and ninety nine rupees plan में बदलना है।"),
            ("A", "Sure. Current plan fifteenth को renew होता है, so change उसी date से लागू होगा।"),
            ("C", "मेरा number और data rollover वैसा ही रहेगा?"),
            ("A", "Yes, your number 7 4 1 0 same रहेगा और unused data thirty days तक roll over होगा।"),
            ("C", "ठीक है, summary भेज दीजिए।"),
            ("A", "Done, plan change scheduled है और summary जल्द मिलेगा।"),
        ],
    },
    {
        "key": "delivery_delay",
        "entities": ["360045"],
        "soft_entities": ["22"],
        "en": [
            ("A", "Bright Retail support, this is Sneha. May I have your order number please?"),
            ("C", "It is 3 6 0 0 4 5. The app says it was out for delivery yesterday but nobody came."),
            ("A", "I am sorry. The courier marked an attempt at four fifteen in the afternoon."),
            ("C", "That is not true, nobody called me."),
            ("A", "I understand your frustration. I will mark it as a failed attempt without contact and reschedule for the twenty second."),
            ("C", "Please make sure they call before coming."),
            ("A", "I have added a note asking the courier to call your registered number before arrival."),
        ],
        "ta": [
            ("A", "பிரைட் ரீட்டெயில் உதவி மையம், நான் ஸ்னேகா பேசுகிறேன். ஆர்டர் எண் சொல்லுங்கள்."),
            ("C", "3 6 0 0 4 5. நேற்று டெலிவரிக்கு வெளியே போட்டதாக ஆப்பில் காட்டியது, ஆனால் யாரும் வரவில்லை."),
            ("A", "மன்னிக்கவும். கூரியர் மதியம் நாலே கால் மணிக்கு முயற்சி என்று பதிவு செய்துள்ளது."),
            ("C", "அது தவறு, யாரும் என்னை அழைக்கவில்லை."),
            ("A", "உங்கள் கோபம் புரிகிறது. தொடர்பு இல்லாத தோல்வி முயற்சி என்று பதிவு செய்து இருபத்தி இரண்டாம் தேதிக்கு மாற்றுகிறேன்."),
            ("C", "வரும்போது கட்டாயம் அழைக்க சொல்லுங்கள்."),
            ("A", "வருவதற்கு முன் பதிவு செய்யப்பட்ட எண்ணுக்கு அழைக்க வேண்டும் என்று குறிப்பு சேர்த்துள்ளேன்."),
        ],
        "hi": [
            ("A", "ब्राइट रिटेल सहायता, मैं स्नेहा बोल रही हूँ। ऑर्डर नंबर बता दीजिए।"),
            ("C", "3 6 0 0 4 5 है। ऐप में दिख रहा था कि कल डिलीवरी के लिए निकला था, लेकिन कोई नहीं आया।"),
            ("A", "माफ कीजिए। कूरियर ने दोपहर चार बजकर पंद्रह मिनट पर प्रयास दर्ज किया है।"),
            ("C", "यह गलत है, किसी ने मुझे कॉल नहीं किया।"),
            ("A", "आपकी नाराजगी समझती हूँ। मैं इसे बिना संपर्क के असफल प्रयास दर्ज करके बाईस तारीख के लिए बदल देती हूँ।"),
            ("C", "आने से पहले जरूर कॉल करवाइए।"),
            ("A", "मैंने नोट जोड़ दिया है कि पहुंचने से पहले पंजीकृत नंबर पर कॉल करें।"),
        ],
        "en+ta": [
            ("A", "Bright Retail support, this is Sneha. May I have your order number please?"),
            ("C", "3 6 0 0 4 5. App-ல yesterday out for delivery-ன்னு காட்டுச்சு, ஆனா யாரும் வரல."),
            ("A", "Sorry about that. Courier marked an attempt at four fifteen in the afternoon."),
            ("C", "அது தப்பு, யாரும் எனக்கு call பண்ணல."),
            ("A", "I understand. I will mark it as a failed attempt without contact and reschedule for the twenty second."),
            ("C", "வரும்போது கண்டிப்பா call பண்ண சொல்லுங்க."),
            ("A", "I have added a note asking the courier to call your registered number before arrival."),
        ],
        "en+hi": [
            ("A", "Bright Retail support, this is Sneha. May I have your order number please?"),
            ("C", "3 6 0 0 4 5 है। App में कल out for delivery दिखा, लेकिन कोई नहीं आया।"),
            ("A", "Sorry about that. Courier ने four fifteen पर attempt mark किया है।"),
            ("C", "यह गलत है, किसी ने call नहीं किया।"),
            ("A", "I understand. I will mark it as failed attempt without contact and reschedule for the twenty second."),
            ("C", "आने से पहले जरूर call करवाइए।"),
            ("A", "I have added a note, courier will call your registered number before arrival."),
        ],
    },
    {
        "key": "address_change",
        "entities": ["600042", "48", "560001"],
        "en": [
            ("A", "Bright Retail, my name is Deepa. How may I help you?"),
            ("C", "I need to change the delivery address on my order to Bangalore."),
            ("A", "I can do that if the order has not been dispatched. The new pin code will be 5 6 0 0 0 1?"),
            ("C", "Yes, 5 6 0 0 0 1, flat number 4 8."),
            ("A", "Updated. The old pin code 6 0 0 0 4 2 has been replaced and delivery takes one extra day."),
            ("C", "That is fine, thank you."),
        ],
        "ta": [
            ("A", "பிரைட் ரீட்டெயில், நான் தீபா பேசுகிறேன். என்ன உதவி?"),
            ("C", "என் ஆர்டரின் டெலிவரி முகவரியை பெங்களூருக்கு மாற்ற வேண்டும்."),
            ("A", "ஆர்டர் அனுப்பப்படவில்லை என்றால் மாற்றலாம். புதிய பின்கோடு 5 6 0 0 0 1 தானே?"),
            ("C", "ஆம், 5 6 0 0 0 1, வீட்டு எண் 4 8."),
            ("A", "புதுப்பிக்கப்பட்டது. பழைய பின்கோடு 6 0 0 0 4 2 மாற்றப்பட்டது, டெலிவரி ஒரு நாள் கூடுதலாகும்."),
            ("C", "பரவாயில்லை, நன்றி."),
        ],
        "hi": [
            ("A", "ब्राइट रिटेल, मैं दीपा बोल रही हूँ। क्या सहायता कर सकती हूँ?"),
            ("C", "मुझे अपने ऑर्डर का डिलीवरी पता बेंगलुरु बदलना है।"),
            ("A", "अगर ऑर्डर भेजा नहीं गया है तो बदल सकती हूँ। नया पिन कोड 5 6 0 0 0 1 है?"),
            ("C", "हाँ, 5 6 0 0 0 1, फ्लैट नंबर 4 8।"),
            ("A", "अपडेट हो गया। पुराना पिन कोड 6 0 0 0 4 2 बदल दिया गया है और डिलीवरी में एक दिन ज्यादा लगेगा।"),
            ("C", "ठीक है, धन्यवाद।"),
        ],
        "en+ta": [
            ("A", "Bright Retail, my name is Deepa. How may I help you?"),
            ("C", "என் order-ஓட delivery address-ஐ Bangalore-க்கு மாத்தணும்."),
            ("A", "I can do that if the order is not dispatched. New pin code 5 6 0 0 0 1, correct?"),
            ("C", "ஆம், 5 6 0 0 0 1, flat number 4 8."),
            ("A", "Updated. Old pin code 6 0 0 0 4 2 replaced, delivery takes one extra day."),
            ("C", "பரவால்ல, thank you."),
        ],
        "en+hi": [
            ("A", "Bright Retail, my name is Deepa. How may I help you?"),
            ("C", "मुझे order का delivery address Bangalore में बदलना है।"),
            ("A", "I can do that if the order is not dispatched. New pin code 5 6 0 0 0 1, correct?"),
            ("C", "हाँ, 5 6 0 0 0 1, flat number 4 8।"),
            ("A", "Updated. Old pin code 6 0 0 0 4 2 replaced, delivery one extra day लेगी।"),
            ("C", "ठीक है, thank you."),
        ],
    },
    {
        "key": "product_defect",
        "entities": ["2201"],
        "soft_entities": ["8"],
        "en": [
            ("A", "Bright Retail support, this is Nithya. How may I help you?"),
            ("C", "The mixer grinder I bought is not working, it stops after two minutes."),
            ("A", "I am sorry. Is this within eight days of delivery?"),
            ("C", "Yes, I received it on the eighth."),
            ("A", "Then you are eligible for a replacement. The service ticket number is 2 2 0 1."),
            ("C", "Will the pickup happen from my home?"),
            ("A", "Yes, the technician will pick it up and the replacement ships within three working days."),
        ],
        "ta": [
            ("A", "பிரைட் ரீட்டெயில் உதவி மையம், நான் நித்யா பேசுகிறேன். என்ன உதவி?"),
            ("C", "நான் வாங்கிய மிக்ஸி வேலை செய்யவில்லை, இரண்டு நிமிடத்தில் நின்றுவிடுகிறது."),
            ("A", "மன்னிக்கவும். டெலிவரி ஆன எட்டு நாட்களுக்குள் தானே?"),
            ("C", "ஆம், எட்டாம் தேதி வந்தது."),
            ("A", "அப்படியானால் மாற்று பொருள் பெற தகுதி உள்ளது. சேவை டிக்கெட் எண் 2 2 0 1."),
            ("C", "பிக்கப் வீட்டிலிருந்து நடக்குமா?"),
            ("A", "ஆம், தொழில்நுட்ப வல்லுநர் வந்து எடுத்துச் செல்வார், மாற்று பொருள் மூன்று வேலை நாட்களில் அனுப்பப்படும்."),
        ],
        "hi": [
            ("A", "ब्राइट रिटेल सहायता, मैं निथ्या बोल रही हूँ। क्या सहायता कर सकती हूँ?"),
            ("C", "मैंने जो मिक्सर ग्राइंडर खरीदा है वह काम नहीं कर रहा, दो मिनट बाद बंद हो जाता है।"),
            ("A", "माफ कीजिए। क्या यह डिलीवरी के आठ दिनों के भीतर है?"),
            ("C", "हाँ, आठ तारीख को मिला था।"),
            ("A", "तो आप बदलाव के लिए पात्र हैं। सेवा टिकट नंबर 2 2 0 1 है।"),
            ("C", "पिकअप मेरे घर से होगा?"),
            ("A", "हाँ, तकनीशियन आकर ले जाएगा और बदलाव तीन कार्य दिवसों में भेज दिया जाएगा।"),
        ],
        "en+ta": [
            ("A", "Bright Retail support, this is Nithya. How may I help you?"),
            ("C", "நான் வாங்கின mixer grinder வேலை செய்யல, two minutes-ல stop ஆகுது."),
            ("A", "Sorry. Is this within eight days of delivery?"),
            ("C", "ஆம், eighth தேதி தான் வந்தது."),
            ("A", "Then you are eligible for replacement. Service ticket number 2 2 0 1."),
            ("C", "Pickup என் வீட்டில இருந்து நடக்குமா?"),
            ("A", "Yes, technician will pick it up and replacement ships within three working days."),
        ],
        "en+hi": [
            ("A", "Bright Retail support, this is Nithya. How may I help you?"),
            ("C", "मैंने जो mixer grinder खरीदा वह काम नहीं कर रहा, two minutes में stop हो जाता है।"),
            ("A", "Sorry. Is this within eight days of delivery?"),
            ("C", "हाँ, eighth को ही मिला था।"),
            ("A", "Then you are eligible for replacement. Service ticket number 2 2 0 1 है।"),
            ("C", "Pickup मेरे घर से होगा?"),
            ("A", "Yes, technician pick करेगा और replacement three working days में ship होगा।"),
        ],
    },
    {
        "key": "cancellation",
        "entities": ["5001234"],
        "soft_entities": ["1200"],
        "en": [
            ("A", "Thank you for calling Bright Travel. This is Meena. How may I help?"),
            ("C", "I want to cancel booking 5 0 0 1 2 3 4 and know the cancellation charge."),
            ("A", "The booking is refundable. The cancellation charge is one thousand two hundred rupees and the rest is refunded in seven days."),
            ("C", "Is there any way to waive it?"),
            ("A", "Because your travel date is more than seventy two hours away, we can waive half of it as a goodwill gesture."),
            ("C", "That works, please cancel it."),
            ("A", "Cancelled. The refund reference will be sent to your email within the hour."),
        ],
        "ta": [
            ("A", "பிரைட் டிராவல் அழைத்ததற்கு நன்றி. நான் மீனா பேசுகிறேன். என்ன உதவி?"),
            ("C", "புக்கிங் 5 0 0 1 2 3 4 ரத்து செய்ய வேண்டும், ரத்து கட்டணம் என்ன?"),
            ("A", "புக்கிங் திரும்பப் பெறக்கூடியது. ரத்து கட்டணம் ஆயிரத்து இருநூறு ரூபாய், மீதி ஏழு நாட்களில் திரும்பும்."),
            ("C", "கட்டணம் தள்ளுபடி செய்ய முடியுமா?"),
            ("A", "உங்கள் பயண தேதி எழுபத்து இரண்டு மணி நேரத்திற்கு மேல் இருப்பதால், நல்லெண்ணமாக பாதியை தள்ளுபடி செய்கிறோம்."),
            ("C", "சரி, ரத்து செய்யுங்கள்."),
            ("A", "ரத்து செய்யப்பட்டது. திரும்பப் பெறும் குறிப்பு ஒரு மணி நேரத்தில் மின்னஞ்சலுக்கு வரும்."),
        ],
        "hi": [
            ("A", "ब्राइट ट्रैवल पर कॉल करने के लिए धन्यवाद। मैं मीना बोल रही हूँ। क्या सहायता कर सकती हूँ?"),
            ("C", "बुकिंग 5 0 0 1 2 3 4 रद्द करनी है, रद्दीकरण शुल्क कितना है?"),
            ("A", "बुकिंग वापसी योग्य है। रद्दीकरण शुल्क एक हजार दो सौ रुपये है और बाकी सात दिनों में वापस आएगा।"),
            ("C", "शुल्क माफ हो सकता है?"),
            ("A", "आपकी यात्रा तिथि बहत्तर घंटे से अधिक दूर है, इसलिए सद्भावना के तौर पर आधा माफ कर देंगे।"),
            ("C", "ठीक है, रद्द कर दीजिए।"),
            ("A", "रद्द हो गया। वापसी संदर्भ एक घंटे में ईमेल पर आ जाएगा।"),
        ],
        "en+ta": [
            ("A", "Thank you for calling Bright Travel. This is Meena. How may I help?"),
            ("C", "Booking 5 0 0 1 2 3 4 cancel பண்ணணும், cancellation charge எவ்வளவு?"),
            ("A", "Booking is refundable. Cancellation charge one thousand two hundred rupees, rest is refunded in seven days."),
            ("C", "Charge waive பண்ண முடியுமா?"),
            ("A", "Your travel date is more than seventy two hours away, so we can waive half as a goodwill gesture."),
            ("C", "சரி, cancel பண்ணுங்க."),
            ("A", "Cancelled. Refund reference will be sent to your email within the hour."),
        ],
        "en+hi": [
            ("A", "Thank you for calling Bright Travel. This is Meena. How may I help?"),
            ("C", "Booking 5 0 0 1 2 3 4 cancel करनी है, cancellation charge कितना है?"),
            ("A", "Booking refundable है। Cancellation charge one thousand two hundred rupees, बाकी seven days में refund होगा।"),
            ("C", "Charge waive हो सकता है?"),
            ("A", "Your travel date seventy two hours से ज्यादा दूर है, so half waive कर सकते हैं goodwill gesture में।"),
            ("C", "ठीक है, cancel कर दीजिए।"),
            ("A", "Cancelled. Refund reference एक घंटे में email पर आ जाएगा।"),
        ],
    },
    {
        "key": "billing_dispute",
        "entities": ["9976543210"],
        "soft_entities": ["749"],
        "en": [
            ("A", "Bright Mobile billing, this is Sanjay. How can I help?"),
            ("C", "My bill is seven hundred and forty nine rupees but I was charged twice this month."),
            ("A", "Let me look. I can see two debits of seven hundred and forty nine on the third and fourth."),
            ("C", "Yes, and I only authorised one."),
            ("A", "The second debit was a system retry. I am raising a dispute and the extra amount will be credited in two billing cycles."),
            ("C", "Can you confirm on my number 9 9 7 6 5 4 3 2 1 0?"),
            ("A", "Yes, a confirmation will go to 9 9 7 6 5 4 3 2 1 0 within ten minutes."),
        ],
        "ta": [
            ("A", "பிரைட் மொபைல் பில்லிங், நான் சஞ்சய் பேசுகிறேன். என்ன உதவி?"),
            ("C", "என் பில் எழுநூற்று நாற்பத்தொன்பது ரூபாய், ஆனால் இந்த மாதம் இரண்டு முறை வசூலிக்கப்பட்டது."),
            ("A", "பார்க்கிறேன். மூன்று மற்றும் நான்காம் தேதி இரண்டு பற்று எழுநூற்று நாற்பத்தொன்பது ரூபாய் தெரிகிறது."),
            ("C", "ஆம், நான் ஒன்றுக்கு மட்டுமே அனுமதித்தேன்."),
            ("A", "இரண்டாவது பற்று கணினி மறுமுயற்சி. நான் புகார் பதிவு செய்கிறேன், கூடுதல் தொகை இரண்டு பில்லிங் சுழற்சியில் வரவு வைக்கப்படும்."),
            ("C", "என் எண் 9 9 7 6 5 4 3 2 1 0 இல் உறுதிப்படுத்த முடியுமா?"),
            ("A", "ஆம், பத்து நிமிடத்தில் 9 9 7 6 5 4 3 2 1 0 க்கு உறுதிப்படுத்தல் வரும்."),
        ],
        "hi": [
            ("A", "ब्राइट मोबाइल बिलिंग, मैं संजय बोल रहा हूँ। क्या सहायता कर सकता हूँ?"),
            ("C", "मेरा बिल सात सौ उनचास रुपये है, लेकिन इस महीने दो बार काटा गया।"),
            ("A", "देखता हूँ। तीसरी और चौथी तारीख को दो डेबिट सात सौ उनचास रुपये दिख रहे हैं।"),
            ("C", "हाँ, मैंने एक ही अधिकृत किया था।"),
            ("A", "दूसरा डेबिट सिस्टम रीट्राई था। मैं विवाद दर्ज कर रहा हूँ और अतिरिक्त राशि दो बिलिंग चक्रों में जमा होगी।"),
            ("C", "मेरे नंबर 9 9 7 6 5 4 3 2 1 0 पर पुष्टि कर सकते हैं?"),
            ("A", "हाँ, दस मिनट में 9 9 7 6 5 4 3 2 1 0 पर पुष्टि संदेश जाएगा।"),
        ],
        "en+ta": [
            ("A", "Bright Mobile billing, this is Sanjay. How can I help?"),
            ("C", "என் bill seven hundred and forty nine rupees, ஆனா இந்த month two times charge ஆச்சு."),
            ("A", "Let me look. I can see two debits of seven hundred and forty nine on the third and fourth."),
            ("C", "ஆம், நான் ஒன்னுக்கு மட்டும் தான் authorise பண்ணேன்."),
            ("A", "Second debit was a system retry. I am raising a dispute, extra amount will be credited in two billing cycles."),
            ("C", "என் number 9 9 7 6 5 4 3 2 1 0-ல confirm பண்ண முடியுமா?"),
            ("A", "Yes, confirmation will go to 9 9 7 6 5 4 3 2 1 0 within ten minutes."),
        ],
        "en+hi": [
            ("A", "Bright Mobile billing, this is Sanjay. How can I help?"),
            ("C", "मेरा bill seven hundred and forty nine rupees है, लेकिन इस month two times charge हुआ।"),
            ("A", "Let me look. Two debits of seven hundred and forty nine on the third and fourth हैं।"),
            ("C", "हाँ, मैंने एक ही authorise किया था।"),
            ("A", "Second debit system retry था। I am raising a dispute, extra amount two billing cycles में credit होगी।"),
            ("C", "मेरे number 9 9 7 6 5 4 3 2 1 0 पर confirm कर सकते हैं?"),
            ("A", "Yes, confirmation 9 9 7 6 5 4 3 2 1 0 पर ten minutes में जाएगा।"),
        ],
    },
    {
        "key": "warranty_claim",
        "entities": ["75409"],
        "soft_entities": ["18"],
        "en": [
            ("A", "Bright Retail service desk, this is Farhan. How may I help you?"),
            ("C", "My washing machine is under warranty but the service centre is asking for payment."),
            ("A", "Let me check the serial number, it is 7 5 4 0 9?"),
            ("C", "Yes, 7 5 4 0 9. I bought it eighteen months ago."),
            ("A", "The warranty runs for twenty four months, so the visit and the part are covered. I will book a free service."),
            ("C", "When can the technician come?"),
            ("A", "The earliest slot is tomorrow between ten and one."),
        ],
        "ta": [
            ("A", "பிரைட் ரீட்டெயில் சேவை மையம், நான் ஃபர்ஹான் பேசுகிறேன். என்ன உதவி?"),
            ("C", "என் வாஷிங் மெஷின் உத்தரவாதத்தில் உள்ளது, ஆனால் சேவை மையம் பணம் கேட்கிறது."),
            ("A", "சீரியல் எண் பார்க்கிறேன், 7 5 4 0 9 தானே?"),
            ("C", "ஆம், 7 5 4 0 9. பதினெட்டு மாதங்களுக்கு முன் வாங்கினேன்."),
            ("A", "உத்தரவாதம் இருபத்து நான்கு மாதங்கள், எனவே வருகை மற்றும் பாகம் இலவசம். இலவச சேவை பதிவு செய்கிறேன்."),
            ("C", "தொழில்நுட்ப வல்லுநர் எப்போது வருவார்?"),
            ("A", "நாளை பத்து முதல் ஒன்று மணிக்குள் முதல் நேரம் கிடைக்கும்."),
        ],
        "hi": [
            ("A", "ब्राइट रिटेल सेवा डेस्क, मैं फरहान बोल रहा हूँ। क्या सहायता कर सकता हूँ?"),
            ("C", "मेरी वॉशिंग मशीन वारंटी में है, लेकिन सेवा केंद्र पैसे मांग रहा है।"),
            ("A", "सीरियल नंबर देखता हूँ, 7 5 4 0 9 है?"),
            ("C", "हाँ, 7 5 4 0 9. मैंने अठारह महीने पहले खरीदा था।"),
            ("A", "वारंटी चौबीस महीने की है, इसलिए विज़िट और पार्ट दोनों मुफ्त हैं। मैं नि:शुल्क सेवा बुक करता हूँ।"),
            ("C", "तकनीशियन कब आ सकता है?"),
            ("A", "कल दस से एक बजे के बीच पहला समय उपलब्ध है।"),
        ],
        "en+ta": [
            ("A", "Bright Retail service desk, this is Farhan. How may I help you?"),
            ("C", "என் washing machine warranty-ல இருக்கு, ஆனா service centre பணம் கேக்குது."),
            ("A", "Let me check the serial number, 7 5 4 0 9, correct?"),
            ("C", "ஆம், 7 5 4 0 9. Eighteen months-க்கு முன்னாடி வாங்கினேன்."),
            ("A", "Warranty runs for twenty four months, so visit and part are covered. I will book a free service."),
            ("C", "Technician எப்போ வருவார்?"),
            ("A", "Earliest slot tomorrow between ten and one."),
        ],
        "en+hi": [
            ("A", "Bright Retail service desk, this is Farhan. How may I help you?"),
            ("C", "मेरी washing machine warranty में है, लेकिन service centre पैसे मांग रहा है।"),
            ("A", "Let me check the serial number, 7 5 4 0 9, correct?"),
            ("C", "हाँ, 7 5 4 0 9. Eighteen months पहले खरीदा था।"),
            ("A", "Warranty twenty four months की है, so visit और part covered हैं। I will book a free service."),
            ("C", "Technician कब आ सकता है?"),
            ("A", "Earliest slot tomorrow ten to one."),
        ],
    },
    {
        "key": "escalation",
        "entities": ["312", "2026001457"],
        "en": [
            ("A", "Bright Retail support, this is Ananya. May I have your complaint number?"),
            ("C", "It is 2 0 2 6 0 0 1 4 5 7 and it has been open for eight days."),
            ("A", "I am escalating this to the resolution team today. The escalation reference is 3 1 2."),
            ("C", "How long will it take now?"),
            ("A", "The team responds within forty eight hours and I will follow up personally."),
            ("C", "Alright, I will wait for the call."),
        ],
        "ta": [
            ("A", "பிரைட் ரீட்டெயில் உதவி மையம், நான் அனன்யா பேசுகிறேன். புகார் எண் சொல்லுங்கள்."),
            ("C", "2 0 2 6 0 0 1 4 5 7, எட்டு நாட்களாக திறந்தே உள்ளது."),
            ("A", "இன்று தீர்வு குழுவுக்கு மேலெழுப்புகிறேன். மேலெழுப்பு குறிப்பு 3 1 2."),
            ("C", "இப்போது எவ்வளவு நேரம் ஆகும்?"),
            ("A", "குழு நாற்பத்து எட்டு மணி நேரத்தில் பதிலளிக்கும், நானே தொடர்ந்து கவனிக்கிறேன்."),
            ("C", "சரி, அழைப்புக்காக காத்திருக்கிறேன்."),
        ],
        "hi": [
            ("A", "ब्राइट रिटेल सहायता, मैं अनन्या बोल रही हूँ। शिकायत नंबर बता दीजिए।"),
            ("C", "2 0 2 6 0 0 1 4 5 7 है और आठ दिनों से खुली है।"),
            ("A", "आज ही समाधान टीम को एस्केलेट कर रही हूँ। एस्केलेशन संदर्भ 3 1 2 है।"),
            ("C", "अब कितना समय लगेगा?"),
            ("A", "टीम अड़तालीस घंटों में जवाब देती है और मैं व्यक्तिगत रूप से फॉलो अप करूंगी।"),
            ("C", "ठीक है, कॉल का इंतज़ार करूंगा।"),
        ],
        "en+ta": [
            ("A", "Bright Retail support, this is Ananya. May I have your complaint number?"),
            ("C", "2 0 2 6 0 0 1 4 5 7, eight days-ஆ open-ஆ இருக்கு."),
            ("A", "I am escalating this to the resolution team today. Escalation reference 3 1 2."),
            ("C", "இப்போ எவ்வளவு நேரம் ஆகும்?"),
            ("A", "Team responds within forty eight hours and I will follow up personally."),
            ("C", "சரி, call-க்கு wait பண்றேன்."),
        ],
        "en+hi": [
            ("A", "Bright Retail support, this is Ananya. May I have your complaint number?"),
            ("C", "2 0 2 6 0 0 1 4 5 7, eight days से open है।"),
            ("A", "I am escalating this to the resolution team today. Escalation reference 3 1 2 है।"),
            ("C", "अब कितना time लगेगा?"),
            ("A", "Team forty eight hours में respond करेगी और I will follow up personally."),
            ("C", "ठीक है, call का wait करूंगा।"),
        ],
    },
]

CONDITIONS = ["en", "ta", "hi", "en+ta", "en+hi"]


async def synth(text: str, voice: str, out: Path) -> None:
    import edge_tts

    communicate = edge_tts.Communicate(text, voice)
    audio = b""
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio += chunk["data"]
    if not audio:
        raise RuntimeError(f"no audio for {voice}: {text[:40]}")
    out.write_bytes(audio)


def mp3_to_float(path: Path, sr: int = 16000):
    import av

    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="flt", layout="mono", rate=sr)
        chunks = []
        for frame in container.decode(stream):
            for rframe in resampler.resample(frame):
                chunks.append(rframe.to_ndarray().reshape(-1))
        for rframe in resampler.resample(None):
            chunks.append(rframe.to_ndarray().reshape(-1))
    return np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, np.float32)


def telephony(samples, sr: int = 16000, noise_db: float = -46.0):
    """Simulate an 8 kHz phone line: band-limit to 300-3400 Hz, resample to 8 kHz."""
    if samples.size == 0:
        return samples
    spectrum = np.fft.rfft(samples)
    freqs = np.fft.rfftfreq(samples.size, 1.0 / sr)
    spectrum[(freqs < 300) | (freqs > 3400)] = 0
    band = np.fft.irfft(spectrum, n=samples.size).astype(np.float32)
    # resample 16 kHz -> 8 kHz (decimate after the band-limit, so no aliasing)
    narrow = band[::2]
    rng = np.random.default_rng(7)
    noise = rng.standard_normal(narrow.size).astype(np.float32)
    noise *= np.sqrt(np.mean(narrow**2) + 1e-12) / (10 ** (-noise_db / 20))
    return (narrow + noise).astype(np.float32)


def write_wav(path: Path, samples, sr: int) -> None:
    import numpy as np

    peak = float(np.max(np.abs(samples))) or 1.0
    pcm = np.clip(samples / peak * 0.85, -1.0, 1.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((pcm * 32767).astype(np.int16).tobytes())


async def build(condition: str, scenario: dict, cache: Path, audio_dir: Path,
                ref_dir: Path, gap_s: float, do_telephony: bool) -> dict:
    import numpy as np

    agent_voice, customer_voice = VOICES[condition]
    turns = scenario[condition]
    pieces = []
    texts = []
    for i, (speaker, text) in enumerate(turns):
        voice = agent_voice if speaker == "A" else customer_voice
        mp3 = cache / f"{condition}_{scenario['key']}_{i}.mp3"
        if not mp3.exists():
            await synth(text, voice, mp3)
        clip = mp3_to_float(mp3)
        pieces.append(clip)
        pieces.append(np.zeros(int(gap_s * 16000), dtype=np.float32))
        texts.append(text.strip())

    audio = np.concatenate(pieces[:-1])
    if do_telephony:
        audio = telephony(audio)
        sr = 8000
    else:
        sr = 16000

    item_id = f"cc_{condition.replace('+', '_')}_{scenario['key']}"
    wav = audio_dir / f"{item_id}.wav"
    write_wav(wav, audio, sr)
    ref = ref_dir / f"{item_id}.txt"
    ref.write_text(" ".join(texts), encoding="utf-8")
    return {
        "id": item_id,
        "path": f"audio/{item_id}.wav",
        "language": condition,
        "reference": f"references/{item_id}.txt",
        "condition": "call-centre, 8 kHz telephony" if do_telephony else "call-centre",
        "speakers": 2,
        "duration_s": round(audio.size / sr, 1),
        "entities": scenario["entities"],
        "soft_entities": scenario.get("soft_entities", []),
        "synthetic": True,
        "license": "generated for evaluation",
    }


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--conditions", nargs="+", default=CONDITIONS)
    parser.add_argument("--scenarios", type=int, default=len(SCENARIOS),
                        help="use only the first N scenarios")
    parser.add_argument("--gap", type=float, default=0.6, help="silence between turns")
    parser.add_argument("--no-telephony", action="store_true",
                        help="keep 16 kHz wideband audio instead of 8 kHz telephony")
    parser.add_argument("--audio-dir", type=Path, default=Path("eval/audio"))
    parser.add_argument("--ref-dir", type=Path, default=Path("eval/references"))
    parser.add_argument("--cache-dir", type=Path, default=Path("eval/.cache/callcentre"))
    parser.add_argument("--manifest", type=Path, default=Path("eval/manifest_callcentre.jsonl"))
    args = parser.parse_args()

    args.audio_dir.mkdir(parents=True, exist_ok=True)
    args.ref_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    entries = []
    for scenario in SCENARIOS[: args.scenarios]:
        for condition in args.conditions:
            if condition not in scenario:
                continue
            entry = await build(condition, scenario, args.cache_dir, args.audio_dir,
                                args.ref_dir, args.gap, not args.no_telephony)
            entries.append(entry)
            print(f"  {entry['id']}: {entry['duration_s']}s ({entry['condition']})")

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n", encoding="utf-8"
    )
    print(f"wrote {len(entries)} items -> {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
