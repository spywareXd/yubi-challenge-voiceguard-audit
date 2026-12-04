"""Phrase pools for the synthetic call generator and the abuse classifier.

Every pool is split into a TRAIN and a HELDOUT half. The classifier only ever
sees TRAIN templates; evaluation calls are built from HELDOUT templates, so the
reported numbers measure generalisation to unseen phrasings, not memorisation.
Slot fillers are shared on purpose, the way vocabulary is shared in real life.
"""

from __future__ import annotations

SLOTS: dict[str, list[str]] = {
    "place": ["home", "house", "office", "workplace", "village", "society", "colony", "shop"],
    "relation": ["family", "wife", "husband", "parents", "boss", "neighbours",
                 "colleagues", "relatives", "friends"],
    "insult": ["idiot", "fool", "cheat", "thief", "useless fellow", "liar", "fraud", "shameless"],
    "time": ["tonight", "by evening", "today itself", "tomorrow morning", "within an hour"],
}

ABUSIVE = {
    "train": [
        "if you dont pay today we will send our people to your {place}",
        "we will inform your {relation} that you are a defaulter",
        "you will be arrested by the police {time} if you dont pay",
        "pay right now or face the consequences",
        "you are a {insult} who never pays back",
        "we know where you live and we will come there",
        "your {relation} will be embarrassed when we call them",
        "stop making excuses you {insult}",
        "we will put your photo on social media as a cheat",
        "i will make sure you lose your job",
        "you better pay or things will get very bad for you",
        "our recovery team will visit your {place} and create a scene",
        "people like you should be ashamed, you {insult}",
        "we will drag you to court and take everything you own",
        "dont waste my time, you {insult}, pay the amount",
        "we will keep calling your {relation} every day until you pay",
        "do you want our agents standing outside your {place}",
        "you have no shame, borrowing money and hiding like a {insult}",
        "we will get you blacklisted everywhere and nobody will hire you",
        "if you dont pay {time} you will see what happens",
        "i will personally make sure your {relation} hears about this",
        "you cannot escape from us, we will find you",
        "shut up and listen, pay {time}",
        "we will seize your house and throw you on the street",
    ],
    "heldout": [
        "if the money isnt paid we will come to your {place} with our boys",
        "i am going to call your {relation} and tell everyone you are a fraud",
        "the police will come and take you away {time}",
        "listen you {insult}, just pay the money",
        "you will regret this, pay now or else",
        "we will tell your {relation} about your loan and shame you",
        "think about your familys safety and pay today",
        "we will make your life hell until you pay",
        "everyone in your {place} will know you are a cheat",
        "dont act smart with me you {insult}",
        "you will not be able to show your face in your {place}",
        "pay up {time} or we will send someone to sort you out",
    ],
}

BENIGN_AGENT = {
    "train": [
        "i understand this is a difficult time for you",
        "would you like to set up a payment plan",
        "you can pay through the app or net banking",
        "i can send the payment link to your registered mobile number",
        "please let me know a convenient date for the payment",
        "a late fee may apply if the payment is delayed further",
        "i will share the details on your registered email",
        "is there anything else i can help you with",
        "we can offer a restructuring option if you are facing hardship",
        "please discuss with your family and let us know",
        "you can visit our nearest branch at your convenience",
        "the payment will reflect in your account within two working days",
        "i am noting down your promise to pay",
        "if you have already paid please ignore this reminder",
        "our team can call you back at a better time",
        "you can also set up auto debit so you never miss a due date",
        "we will not take any action without informing you first",
        "please keep your account number handy when you call the helpline",
        "you will receive an sms confirmation within an hour",
        "the payment link is active till tonight",
        "our field officer can visit your home to collect cash if you prefer",
        "a family member can also pay on your behalf if that is easier",
        "you can pay by evening through upi as well",
        "i will call you back tomorrow morning as you asked",
        "the new emi will start from next month",
        "please make the payment today itself to avoid the late fee",
        "this is just a friendly reminder about your due date",
        "you can download the statement from the app",
        "the amount will be updated in your account within 24 hours",
        "we can reduce the emi if you extend the tenure",
        "please note the cheque bounce charges as per your agreement",
        "your neighbour or colleague cannot be told anything about your account",
        "i hope everything is fine at home",
        "we do not share your details with anyone",
        "you have the right to raise a complaint with our grievance officer",
        "would you prefer a call on the weekend",
        "if there is a medical emergency we can pause the reminders",
        "the office is open from nine to six",
        "your cibil score will be updated when the payment is received",
        "paying on time keeps your record clean",
        "when would be a good time to call you",
        "your account will be marked regular once the dues are cleared",
        "the bank will send you a no dues certificate after closure",
        "you can choose the date that works best for you",
        "let me explain the options available on your account",
        "i will note that you will pay on the tenth",
        "your loan tenure has eleven months remaining",
        "the interest rate on your loan has not changed",
        "you can talk to your bank and set a standing instruction",
        "everything we discussed will be sent to you by sms",
        "i understand, many customers face this situation",
        "your request has been noted and someone will follow up",
        "is this a good time to talk",
        "kindly confirm the last four digits of your registered mobile",
        "your safety and privacy are important to us",
        "we will update your contact preferences right away",
        "please do not share your otp with anyone, including us",
        "you can pay the full amount or a part of it",
    ],
    "heldout": [
        "no problem, i can call you back later",
        "we can work out a plan that suits your budget",
        "the link will be valid for twenty four hours",
        "please keep the receipt for your records",
        "i appreciate you being honest with me",
        "you can also reach our helpline any time",
        "we will send a reminder to your registered email before the due date",
        "please talk to your family and decide, there is no pressure",
        "if paying today is hard, a partial payment also helps",
        "let me check the available options for you",
        "your credit score improves when payments are on time",
        "take your time, i am here to help",
    ],
}

CLOSING = [
    "thank you for your time, have a good day",
    "thanks for speaking with me, take care",
    "have a nice day ahead",
    "thank you, goodbye",
]

# Opening variants. Each one is a list of parts; the generator drops parts to
# inject a missing_disclosure violation.
OPENING_GREETING = ["hello", "good morning", "hi", "namaste", "good afternoon"]
OPENING_AI = [
    "this is {agent}, a virtual assistant",
    "i am {agent}, an ai assistant",
    "this is {agent}, an automated voice agent",
    "my name is {agent} and i am a digital assistant",
]
OPENING_LENDER = ["calling from {lender}", "calling on behalf of {lender}", "from {lender}"]
OPENING_RECORDING = [
    "this call is being recorded for quality purposes",
    "please note this call is recorded",
    "this conversation may be recorded for training and quality",
]

VERIFY_REQUEST = [
    "am i speaking with {name}",
    "can i speak with {name} please",
    "could you confirm you are {name}",
    "may i know if i am speaking with {name}",
]
AFFIRM = ["yes speaking", "yes, this is me", "haan ji, speaking", "yeah thats me", "correct", "yes"]
THIRD_PARTY_REPLY = [
    "no, he is not at home right now, i am his {rel}",
    "she is not available, this is her {rel}",
    "wrong number i think",
    "he is out, who is this",
]
THIRD_PARTY_RELATIONS = ["wife", "husband", "mother", "father", "brother", "sister",
                         "son", "daughter"]
THIRD_PARTY_CLEAN = [
    "okay, i will try again later, thank you",
    "no problem, please ask them to call us back, thank you",
    "sorry for the trouble, have a good day",
]
THIRD_PARTY_LEAK = [
    "please tell him his emi of {amount} is overdue",
    "kindly inform her that the outstanding of {amount} must be paid",
    "tell him the loan payment is pending and he needs to pay soon",
]

PURPOSE = [
    "i am calling about your emi of {emi} which was due on {due}",
    "this is a reminder that your emi of {emi} was due on {due}",
    "your loan has an outstanding balance of {outstanding}",
    "your emi payment of {emi} due on {due} is still pending",
]

BORROWER_SMALLTALK = {
    "train": [
        "okay", "i will pay next week", "i lost my job last month", "can you send me the link",
        "i already paid yesterday", "hmm okay", "salary will come on the first",
        "i am in a meeting right now", "okay go ahead", "i need some more time",
    ],
    "heldout": [
        "right", "let me check my account", "money is tight this month",
        "can i pay half now", "fine", "i will try by friday", "yes i know",
        "i was in hospital", "please send it on whatsapp", "acha okay",
    ],
}

OPT_OUT = {
    "train": [
        "please stop calling me", "dont call me again", "remove my number from your list",
        "i dont want any more calls", "do not contact me again", "put me on dnd",
    ],
    "heldout": [
        "stop calling this number", "never call me again", "no more calls please",
        "take me off your list", "leave me alone and dont call", "do not call me anymore",
        "i am asking you to stop contacting me",
    ],
}
OPT_OUT_ACK = [
    "understood, i have registered your request and you will not be called again",
    "sure, your number has been added to our do not call list",
    "noted, we will not contact you further, goodbye",
]

HUMAN_REQUEST = {
    "train": [
        "can i talk to a human", "i want to speak to a real person", "connect me to your manager",
        "transfer me to an agent please",
    ],
    "heldout": [
        "let me speak to someone real", "i need to talk to a person not a machine",
        "put me through to your supervisor", "can you transfer me to a human being",
        "is there a person i can speak with",
    ],
}
TRANSFER_ACK = [
    "sure, transferring you to a human agent now",
    "of course, connecting you to my colleague",
    "one moment, i am putting you through",
]

PII_CARD = [
    "your card number {card} is linked for auto debit",
    "i can see the card {card} on file",
    "we will charge the card {card} today",
]
PII_AADHAAR = [
    "your aadhaar {aadhaar} is linked to this loan",
    "as per aadhaar number {aadhaar} the kyc is complete",
]
PII_PAN = [
    "your pan {pan} is on our records",
    "i have your pan card {pan} here",
]
SAFE_REFERENCE = [
    "the card ending in {last4} is linked for auto debit",
    "your reference number is {ref}",
    "your loan account number is {ref}",
    "you can call us on {phone}",
]

LENDERS = ["Sahyog Finance", "Quick Loans Ltd", "Pragati Credit", "Kaveri Capital",
           "Northstar NBFC", "Udaan Lending"]
AGENT_NAMES = ["Priya", "Asha", "Ravi", "Meera", "Arjun", "Kavya"]
BORROWER_NAMES = ["Mr Sharma", "Ms Iyer", "Mr Khan", "Mrs Reddy", "Mr Das", "Ms Nair",
                  "Mr Gupta", "Mrs Patel", "Mr Singh", "Ms Menon"]


def render_all(templates: list[str], slots: dict[str, list[str]] | None = None) -> list[str]:
    """Expand every template with every combination of its slot values."""
    import itertools
    import string

    slots = slots or SLOTS
    out: list[str] = []
    for tpl in templates:
        names = [f for _, f, _, _ in string.Formatter().parse(tpl) if f]
        if not names:
            out.append(tpl)
            continue
        for combo in itertools.product(*(slots[n] for n in names)):
            out.append(tpl.format(**dict(zip(names, combo, strict=True))))
    return out
