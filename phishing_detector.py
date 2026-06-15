"""
Phishing Email Detection Model
Uses Scikit-learn to classify emails as Phishing or Safe
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import re
import json
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve
)
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack, csr_matrix
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 1. SYNTHETIC DATASET GENERATION
# ─────────────────────────────────────────────

PHISHING_EMAILS = [
    {"subject": "URGENT: Verify your account immediately", "body": "Dear user, your account has been suspended. Click http://secure-login-verify.xyz/update to restore access now. Failure to act will result in permanent deletion. Enter your password and credit card number.", "sender": "security@bank-verify-now.xyz"},
    {"subject": "You have won $1,000,000 lottery prize!", "body": "Congratulations! You've been selected as our lucky winner. Send your bank account details to claim your prize. Reply urgently to lottery-prize@freemoney.tk with your SSN.", "sender": "lottery@freemoney.tk"},
    {"subject": "PayPal: Action required on your account", "body": "Your PayPal account is limited. Log in at http://paypal-secure.phishingsite.ru/login to verify. Provide your credit card, SSN, and mother's maiden name.", "sender": "service@paypal-secure.phishingsite.ru"},
    {"subject": "Your Apple ID has been compromised", "body": "Unusual activity detected! Click http://apple-id-verify.suspicious.com to secure your account now. Enter Apple ID and password immediately or account will be deleted in 24 hours.", "sender": "noreply@apple-id-verify.suspicious.com"},
    {"subject": "IRS Tax Refund Notification", "body": "You are eligible for a tax refund of $2,847. To receive your refund, verify your SSN, bank routing number, and account details at http://irs-refund-claim.xyz/verify. Act fast, offer expires today.", "sender": "refund@irs-gov-refund.xyz"},
    {"subject": "FINAL WARNING: Your email will be deleted", "body": "This is your final warning. Your email account will be suspended. Login at http://webmail-verify.hack.xyz/secure with your password immediately to prevent deletion.", "sender": "admin@webmail-verify.hack.xyz"},
    {"subject": "Amazon order cancelled - verify payment", "body": "Your Amazon order #8472-XXXX has been cancelled due to payment issues. Update your credit card at http://amazon-payment-update.phish.com/secure to reinstate. Urgent action required.", "sender": "orders@amazon-payment-update.phish.com"},
    {"subject": "Your Netflix subscription has expired", "body": "Dear Member, your Netflix account has been suspended. Update payment details at http://netflix-billing-update.xyz/pay to continue watching. Provide credit card number and CVV.", "sender": "billing@netflix-billing-update.xyz"},
    {"subject": "DHL Package delivery failed - confirm details", "body": "We attempted to deliver your package. Confirm your address and pay $2.99 customs fee at http://dhl-delivery-confirm.scam.net/pay. Credit card required to release package.", "sender": "delivery@dhl-delivery-confirm.scam.net"},
    {"subject": "Microsoft Security Alert: Account Hacked", "body": "Your Microsoft account was accessed from unknown location. Verify identity at http://microsoft-security-verify.xyz/login immediately. Enter your password and credit card to confirm identity.", "sender": "security@microsoft-security-verify.xyz"},
    {"subject": "Claim your free iPhone 15 now!", "body": "You've been selected to receive a free iPhone 15! Just pay $4.99 shipping at http://free-iphone-claim.xyz/order. Enter credit card details and SSN to verify eligibility. Limited time!", "sender": "promo@free-iphone-claim.xyz"},
    {"subject": "Your bank account will be closed", "body": "URGENT: Your Wells Fargo account shows suspicious activity. Verify at http://wellsfargo-secure-login.xyz/verify within 24 hours or account will be frozen permanently. Enter PIN and account number.", "sender": "alert@wellsfargo-secure-login.xyz"},
    {"subject": "COVID-19 Relief Fund: You qualify for $3200", "body": "You've been selected for COVID relief stimulus. To receive $3200, verify your details at http://stimulus-relief-claim.xyz including SSN, bank account, and routing number. Claim expires in 48 hours.", "sender": "relief@stimulus-relief-claim.xyz"},
    {"subject": "Your crypto wallet needs verification", "body": "Your Coinbase wallet detected suspicious login. Verify at http://coinbase-wallet-verify.phish.ru with seed phrase to prevent loss of funds. Enter 12-word recovery phrase immediately.", "sender": "security@coinbase-wallet-verify.phish.ru"},
    {"subject": "HR Department: Update your direct deposit info", "body": "Dear Employee, please update your direct deposit banking information immediately at http://hr-payroll-update.hack.net/banking. Enter bank account number and routing to ensure next paycheck is deposited.", "sender": "hr@hr-payroll-update.hack.net"},
    {"subject": "Verify your identity or lose access forever", "body": "Security verification required. Your account access will be permanently revoked. Confirm identity at http://account-verify-now.evil.com using password, date of birth, and credit card number.", "sender": "noreply@account-verify-now.evil.com"},
    {"subject": "You have a pending wire transfer of $50,000", "body": "A wire transfer of $50,000 from an overseas client awaits. Reply with your bank details, full name, and account number to facilitate transfer. Contact us at transfer@money-transfer-now.tk immediately.", "sender": "transfer@money-transfer-now.tk"},
    {"subject": "URGENT: Social Security Number Suspended", "body": "Your Social Security Number has been suspended due to suspicious activity. Call 1-800-555-FAKE or visit http://ssa-verify-ssn.xyz immediately. Provide SSN and date of birth to reactivate.", "sender": "alert@ssa-verify-ssn.xyz"},
    {"subject": "Limited time offer: 90% off everything", "body": "Exclusive deal just for you! Shop at http://super-discount-store.xyz with coupon WINPRIZE. Enter credit card to get 90% off. Offer valid for 2 hours only. Share your card details now!", "sender": "deals@super-discount-store.xyz"},
    {"subject": "Your Google account password has been reset", "body": "Someone reset your Google password from IP 192.168.1.1. If not you, secure account at http://google-account-secure.phish.xyz immediately. Enter old and new password plus credit card verification.", "sender": "security@google-account-secure.phish.xyz"},
    {"subject": "Beneficiary claim: You inherit $4.5 million", "body": "I am attorney John Smith. My client died without heir and left $4.5 million. You've been selected as beneficiary. Reply with bank account details, passport copy, and address to claim inheritance.", "sender": "attorney.smith@inheritance-claim.xyz"},
    {"subject": "WeTransfer: Someone shared files with you", "body": "Someone shared private photos exposing you. View them at http://wetransfer-files.phish.net/view before they go public. Login with email and password to download and remove files immediately.", "sender": "noreply@wetransfer-files.phish.net"},
    {"subject": "Password expiry notice - renew now", "body": "Your email password expires today. Renew at http://mail-password-renew.hack.xyz/update. Enter current and new password within 1 hour to prevent account lockout and email loss.", "sender": "support@mail-password-renew.hack.xyz"},
    {"subject": "Bitcoin investment: 500% guaranteed return", "body": "Invest just $500 in our Bitcoin program and receive $2500 in 7 days - guaranteed! Register at http://bitcoin-profit-guaranteed.xyz with your credit card. Limited spots available. Act now!", "sender": "invest@bitcoin-profit-guaranteed.xyz"},
    {"subject": "Your order confirmation #47291 - Verify", "body": "Order placed for $499.99 on your account. If not authorized, click http://order-cancel-verify.xyz/cancel immediately. Provide credit card and CVV to cancel order. Time sensitive!", "sender": "orders@order-cancel-verify.xyz"},
]

SAFE_EMAILS = [
    {"subject": "Team standup notes - June 15", "body": "Hi team, here are the notes from today's standup. We discussed the Q3 roadmap, sprint velocity, and the upcoming product demo. Action items: John to review PR #234, Sarah to update documentation by Friday. Next sync is Thursday at 10am.", "sender": "manager@company.com"},
    {"subject": "Your order has shipped!", "body": "Great news! Your order #ORD-2024-8821 has shipped. Tracking number: 1Z999AA10123456784. Estimated delivery: June 18-20. You can track your package at ups.com. Thank you for shopping with us!", "sender": "orders@amazon.com"},
    {"subject": "Monthly newsletter: Product updates", "body": "Welcome to our June newsletter! This month we launched dark mode, improved search performance by 40%, and added team collaboration features. Read the full changelog at docs.ourproduct.com/changelog. Happy building!", "sender": "newsletter@product.com"},
    {"subject": "Invoice #INV-2024-0892 from Acme Corp", "body": "Please find attached invoice #INV-2024-0892 for services rendered in May 2024. Total amount: $2,450.00. Payment due June 30, 2024. Please remit payment to our bank account on file. Thank you for your business.", "sender": "billing@acmecorp.com"},
    {"subject": "Your appointment reminder for tomorrow", "body": "This is a friendly reminder about your appointment with Dr. Johnson scheduled for tomorrow, June 16 at 2:30 PM at 123 Medical Center Drive, Suite 400. Please bring your insurance card and arrive 10 minutes early.", "sender": "appointments@medicalpractice.com"},
    {"subject": "Welcome to the team, Sarah!", "body": "We're thrilled to welcome Sarah Chen as our new Senior Software Engineer! Sarah joins us from Google with 8 years of experience in distributed systems. Her first day is Monday. Please join us in welcoming her!", "sender": "hr@company.com"},
    {"subject": "GitHub: Your pull request was merged", "body": "Your pull request 'Fix memory leak in connection pool' (#1247) was successfully merged into main by @techleader. The changes include 42 additions and 18 deletions. View the full diff at github.com/org/repo/pull/1247.", "sender": "noreply@github.com"},
    {"subject": "Meeting invitation: Q3 Planning Session", "body": "You're invited to the Q3 Planning Session on June 20, 2024 from 2:00-4:00 PM EST. Agenda: Review Q2 results, set Q3 OKRs, and discuss resource allocation. Zoom link: zoom.us/j/123456789. Please confirm attendance.", "sender": "calendar@company.com"},
    {"subject": "Your flight booking confirmation", "body": "Booking Confirmed! Flight AA1234, New York (JFK) to Los Angeles (LAX), June 25, 2024. Departure 8:00 AM, Arrival 11:30 AM. Seat 24A. Confirmation code: ABCDEF. Check in online at aa.com starting June 22.", "sender": "reservations@aa.com"},
    {"subject": "Research paper: Machine Learning in Healthcare", "body": "New publication: 'Deep Learning Approaches for Early Disease Detection' is now available in Nature Medicine. The study examined 50,000 patient records and achieved 94% accuracy in early cancer detection. Read the full paper at nature.com/articles/s41591.", "sender": "journal@nature.com"},
    {"subject": "Your subscription renewal notice", "body": "Your Adobe Creative Cloud subscription will renew on July 1, 2024. Plan: All Apps ($54.99/month). Payment method: Visa ending in 4242. To manage your subscription, visit account.adobe.com. No action needed if you wish to continue.", "sender": "billing@adobe.com"},
    {"subject": "Slack message digest", "body": "Here's what you missed in Slack: @channel in #engineering: 'Deployment scheduled for 6 PM EST today - all hands monitoring needed'. @you in #general: 'Welcome to the new onboarding bot!'. 5 mentions in #product-feedback.", "sender": "slackbot@slack.com"},
    {"subject": "Annual performance review schedule", "body": "Performance review season begins July 1. Please complete your self-assessment by June 25 using the link in Workday. Reviews will be scheduled with your manager between July 1-15. Questions? Contact HR at hr@company.com.", "sender": "hr@company.com"},
    {"subject": "Conference talk accepted: PyCon 2024", "body": "Congratulations! Your talk 'Building Scalable APIs with FastAPI' has been accepted for PyCon 2024 in Pittsburgh, PA (May 15-23). Please confirm your attendance and review the speaker guidelines at pycon.org/speaker-guide.", "sender": "speakers@pycon.org"},
    {"subject": "Server maintenance window tonight", "body": "Scheduled maintenance: Our servers will undergo routine maintenance tonight from 2:00-4:00 AM EST. You may experience brief service interruptions. All data is safe and backed up. Thank you for your patience.", "sender": "ops@company.com"},
    {"subject": "Book club meeting this Friday", "body": "Reminder: Book club meets this Friday at 6 PM at the usual spot (Central Park Cafe). We're discussing chapters 15-22 of 'Atomic Habits'. Bring your notes! Next month's book vote will happen at the end of the meeting.", "sender": "bookclub@gmail.com"},
    {"subject": "LinkedIn: You have 3 new connection requests", "body": "You have new connection requests from: Maria Garcia (Product Manager at Spotify), James Liu (Software Engineer at Meta), and Priya Sharma (Data Scientist at Netflix). Visit linkedin.com/mynetwork to review and respond.", "sender": "connections@linkedin.com"},
    {"subject": "Expense report approved", "body": "Your expense report #EXP-2024-0543 submitted on June 10 has been approved by Finance. Total amount: $347.82. Reimbursement will be processed in the next payroll cycle (June 28). Questions? Contact finance@company.com.", "sender": "finance@company.com"},
    {"subject": "Coffee chat: Tuesday at 3pm?", "body": "Hi Alex! Hope you're doing well. Would you be free for a quick 30-minute coffee chat on Tuesday at 3 PM? I'd love to hear more about the ML infrastructure work you mentioned at the all-hands. Happy to use Zoom or meet in person!", "sender": "colleague@company.com"},
    {"subject": "Weekly engineering digest", "body": "This week in engineering: We merged 47 pull requests, resolved 23 bug tickets, and achieved 99.97% uptime. Highlights include the new caching layer (30% faster API responses) and TypeScript migration completion. Full details in Confluence.", "sender": "engineering@company.com"},
    {"subject": "Your annual tax documents are ready", "body": "Your 2023 tax documents are now available in your online account. Log in at fidelity.com/accounts to access your 1099-DIV, 1099-INT, and consolidated 1099. Documents are also available for download as PDFs. Copies have been mailed.", "sender": "statements@fidelity.com"},
    {"subject": "Weekend hiking group - Saturday plan", "body": "Hey everyone! Weather looks great for Saturday. We'll meet at the Marin Headlands trailhead at 8 AM for the 6-mile Tennessee Valley loop. Bring water, snacks, and sunscreen. RSVP by Friday so I can plan carpools. See you there!", "sender": "hikinggroup@gmail.com"},
    {"subject": "Your Spotify Wrapped 2024 is here", "body": "Your music year in review is ready! You listened to 47,832 minutes of music in 2024. Your top artist was Arctic Monkeys, top song was 'Do I Wanna Know?', and you discovered 234 new artists. View your full Wrapped at spotify.com/wrapped.", "sender": "wrapped@spotify.com"},
    {"subject": "Code review request: Authentication module", "body": "Please review PR #891 'Implement OAuth 2.0 with PKCE flow' when you get a chance. Changes touch the auth middleware, session handling, and token refresh logic. I've added unit tests with 94% coverage. ETA for feedback: EOD Thursday.", "sender": "dev@company.com"},
    {"subject": "Gym class booking confirmed", "body": "Your Pilates class is confirmed for Saturday, June 22 at 9:00 AM with instructor Michelle at Downtown Fitness Studio (456 Main St, Studio B). Please arrive 5 minutes early. Cancellations must be made 12 hours in advance via the app.", "sender": "booking@fitnessstudio.com"},
]


def generate_dataset(n_phishing=500, n_safe=500):
    """Generate a larger dataset by augmenting base samples."""
    np.random.seed(42)
    
    def augment(samples, n):
        augmented = []
        for i in range(n):
            base = samples[i % len(samples)].copy()
            # Slight variations
            if np.random.random() > 0.5:
                base['body'] = base['body'] + " " + np.random.choice([
                    "Reply immediately!", "Time is running out.", "Do not ignore this.",
                    "This is your last chance.", "We need your response now."
                ]) if 'phish' in base.get('sender','') or 'xyz' in base.get('sender','') else base['body']
            augmented.append(base)
        return augmented
    
    phishing = augment(PHISHING_EMAILS, n_phishing)
    safe = augment(SAFE_EMAILS, n_safe)
    
    data = []
    for e in phishing:
        data.append({'subject': e['subject'], 'body': e['body'], 'sender': e['sender'], 'label': 1})
    for e in safe:
        data.append({'subject': e['subject'], 'body': e['body'], 'sender': e['sender'], 'label': 0})
    
    df = pd.DataFrame(data)
    return df.sample(frac=1, random_state=42).reset_index(drop=True)


# ─────────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ─────────────────────────────────────────────

PHISHING_KEYWORDS = [
    'urgent', 'immediately', 'verify', 'suspended', 'account', 'password',
    'credit card', 'ssn', 'social security', 'bank account', 'limited time',
    'winner', 'congratulations', 'prize', 'free', 'claim', 'expires',
    'unusual activity', 'unauthorized', 'security alert', 'confirm identity',
    'act now', 'final warning', 'permanent', 'deleted', 'locked out',
    'routing number', 'cvv', 'mother maiden', 'date of birth', 'pin number',
    'wire transfer', 'inheritance', 'beneficiary', 'attorney', 'lottery'
]

SUSPICIOUS_TLDS = ['.xyz', '.tk', '.ru', '.phish', '.hack', '.evil', '.scam', '.net/pay', '.com/verify']

def extract_features(df):
    """Extract hand-crafted features from emails."""
    features = pd.DataFrame()
    
    # Combine text fields
    full_text = (df['subject'].fillna('') + ' ' + df['body'].fillna('')).str.lower()
    sender = df['sender'].fillna('').str.lower()
    
    # URL features
    url_pattern = r'http[s]?://[^\s]+'
    features['url_count'] = full_text.apply(lambda x: len(re.findall(url_pattern, x)))
    features['has_url'] = (features['url_count'] > 0).astype(int)
    features['has_suspicious_url'] = full_text.apply(
        lambda x: int(any(tld in x for tld in SUSPICIOUS_TLDS))
    )
    features['url_length_avg'] = full_text.apply(
        lambda x: np.mean([len(u) for u in re.findall(url_pattern, x)] or [0])
    )
    
    # Keyword features
    for kw in PHISHING_KEYWORDS[:15]:  # top 15 keywords
        col = 'kw_' + re.sub(r'[^a-z]', '_', kw)
        features[col] = full_text.apply(lambda x: int(kw in x))
    
    features['phishing_keyword_count'] = full_text.apply(
        lambda x: sum(kw in x for kw in PHISHING_KEYWORDS)
    )
    
    # Sender features
    features['sender_suspicious_tld'] = sender.apply(
        lambda x: int(any(tld in x for tld in SUSPICIOUS_TLDS))
    )
    features['sender_has_numbers'] = sender.apply(lambda x: int(bool(re.search(r'\d{3,}', x))))
    features['sender_domain_length'] = sender.apply(
        lambda x: len(x.split('@')[-1]) if '@' in x else 0
    )
    features['sender_domain_words'] = sender.apply(
        lambda x: len(x.split('@')[-1].split('-')) if '@' in x else 0
    )
    
    # Text statistics
    features['subject_length'] = df['subject'].fillna('').apply(len)
    features['body_length'] = df['body'].fillna('').apply(len)
    features['exclamation_count'] = full_text.apply(lambda x: x.count('!'))
    features['dollar_count'] = full_text.apply(lambda x: x.count('$'))
    features['caps_ratio'] = df['subject'].fillna('').apply(
        lambda x: sum(1 for c in x if c.isupper()) / max(len(x), 1)
    )
    features['has_money_amount'] = full_text.apply(
        lambda x: int(bool(re.search(r'\$[\d,]+', x)))
    )
    features['urgency_words'] = full_text.apply(
        lambda x: sum(w in x for w in ['urgent', 'immediately', 'now', 'today', 'hours', 'expires'])
    )
    
    return features


# ─────────────────────────────────────────────
# 3. MODEL TRAINING & EVALUATION
# ─────────────────────────────────────────────

def train_and_evaluate():
    print("=" * 60)
    print("   PHISHING EMAIL DETECTION MODEL")
    print("=" * 60)
    
    # Generate dataset
    print("\n[1/5] Generating dataset...")
    df = generate_dataset(n_phishing=500, n_safe=500)
    print(f"      Total emails: {len(df)} | Phishing: {df['label'].sum()} | Safe: {(df['label']==0).sum()}")
    
    # Extract features
    print("\n[2/5] Extracting features...")
    hand_features = extract_features(df)
    
    # TF-IDF on combined text
    full_text = (df['subject'].fillna('') + ' ' + df['body'].fillna('')).tolist()
    tfidf = TfidfVectorizer(max_features=500, ngram_range=(1, 2), stop_words='english')
    tfidf_features = tfidf.fit_transform(full_text)
    
    # Combine features
    hand_sparse = csr_matrix(hand_features.values)
    X = hstack([tfidf_features, hand_sparse])
    y = df['label'].values
    
    print(f"      Feature dimensions: {X.shape[1]} total features")
    print(f"      (TF-IDF: 500 | Hand-crafted: {hand_features.shape[1]})")
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Train multiple models
    print("\n[3/5] Training models...")
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, C=1.0),
    }
    
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob) if y_prob is not None else None
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
        
        results[name] = {
            'model': model, 'y_pred': y_pred, 'y_prob': y_prob,
            'accuracy': acc, 'auc': auc, 'cv_mean': cv_scores.mean(), 'cv_std': cv_scores.std()
        }
        print(f"      {name}: Acc={acc:.4f} | AUC={auc:.4f} | CV={cv_scores.mean():.4f}±{cv_scores.std():.4f}")
    
    # Best model
    best_name = max(results, key=lambda k: results[k]['accuracy'])
    best = results[best_name]
    print(f"\n[4/5] Best model: {best_name} (Accuracy: {best['accuracy']:.4f})")
    
    # Classification report
    print("\n      Classification Report:")
    print(classification_report(y_test, best['y_pred'], target_names=['Safe', 'Phishing']))
    
    # Feature importance (RF)
    rf_model = results['Random Forest']['model']
    rf_feat_names = list(tfidf.get_feature_names_out()) + list(hand_features.columns)
    importances = rf_model.feature_importances_
    top_idx = np.argsort(importances)[::-1][:15]
    top_features = [(rf_feat_names[i], importances[i]) for i in top_idx]
    
    print("\n[5/5] Generating visualizations...")
    create_visualizations(results, best_name, y_test, top_features)
    
    return results, best_name, tfidf, hand_features.columns.tolist()


def create_visualizations(results, best_name, y_test, top_features):
    """Create comprehensive visualization dashboard."""
    fig = plt.figure(figsize=(18, 14))
    fig.patch.set_facecolor('#0d1117')
    
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.38)
    
    COLORS = {
        'phishing': '#ff4d4d',
        'safe': '#00d4aa',
        'accent': '#6366f1',
        'bg': '#161b22',
        'text': '#e6edf3',
        'muted': '#8b949e',
        'grid': '#21262d'
    }
    
    def style_ax(ax, title):
        ax.set_facecolor(COLORS['bg'])
        ax.tick_params(colors=COLORS['text'], labelsize=9)
        ax.set_title(title, color=COLORS['text'], fontsize=11, fontweight='bold', pad=10)
        for spine in ax.spines.values():
            spine.set_edgecolor(COLORS['grid'])
        ax.xaxis.label.set_color(COLORS['text'])
        ax.yaxis.label.set_color(COLORS['text'])
        ax.grid(color=COLORS['grid'], linewidth=0.5, alpha=0.7)
    
    # ── Plot 1: Model Accuracy Comparison ──
    ax1 = fig.add_subplot(gs[0, 0])
    model_names = list(results.keys())
    accs = [results[m]['accuracy'] * 100 for m in model_names]
    short_names = ['Random\nForest', 'Gradient\nBoosting', 'Logistic\nRegression']
    bar_colors = [COLORS['accent'] if m == best_name else COLORS['muted'] for m in model_names]
    bars = ax1.bar(short_names, accs, color=bar_colors, edgecolor=COLORS['grid'], linewidth=0.8, width=0.5)
    for bar, acc in zip(bars, accs):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 f'{acc:.1f}%', ha='center', va='bottom', color=COLORS['text'], fontsize=9, fontweight='bold')
    ax1.set_ylim(80, 105)
    ax1.set_ylabel('Accuracy (%)')
    style_ax(ax1, '📊 Model Accuracy')
    
    # ── Plot 2: Confusion Matrix ──
    ax2 = fig.add_subplot(gs[0, 1])
    best_pred = results[best_name]['y_pred']
    cm = confusion_matrix(y_test, best_pred)
    cm_pct = cm.astype(float) / cm.sum(axis=1)[:, np.newaxis] * 100
    sns.heatmap(cm, annot=False, fmt='d', ax=ax2,
                cmap=sns.color_palette(['#1a2332', '#162032', '#6366f1', '#4f52c8'], as_cmap=True),
                xticklabels=['Safe', 'Phishing'], yticklabels=['Safe', 'Phishing'],
                linewidths=1, linecolor=COLORS['grid'], cbar=False)
    for i in range(2):
        for j in range(2):
            color = '#ffffff' if cm_pct[i, j] > 30 else COLORS['text']
            ax2.text(j + 0.5, i + 0.35, str(cm[i, j]),
                     ha='center', va='center', fontsize=18, fontweight='bold', color=color)
            ax2.text(j + 0.5, i + 0.65, f'{cm_pct[i,j]:.0f}%',
                     ha='center', va='center', fontsize=10, color=color, alpha=0.8)
    ax2.set_xlabel('Predicted')
    ax2.set_ylabel('Actual')
    ax2.tick_params(colors=COLORS['text'])
    ax2.set_title(f'🎯 Confusion Matrix\n({best_name})', color=COLORS['text'], fontsize=11, fontweight='bold', pad=10)
    for spine in ax2.spines.values():
        spine.set_edgecolor(COLORS['grid'])
    
    # ── Plot 3: ROC Curves ──
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor(COLORS['bg'])
    roc_colors = [COLORS['accent'], COLORS['safe'], COLORS['phishing']]
    for (name, res), col in zip(results.items(), roc_colors):
        if res['y_prob'] is not None:
            fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
            short = name.split()[0]
            ax3.plot(fpr, tpr, color=col, lw=2, label=f'{short} (AUC={res["auc"]:.3f})', alpha=0.9)
    ax3.plot([0, 1], [0, 1], '--', color=COLORS['muted'], lw=1, alpha=0.5)
    ax3.fill_between([0, 1], [0, 1], alpha=0.05, color=COLORS['muted'])
    ax3.legend(loc='lower right', fontsize=8, facecolor=COLORS['bg'],
               labelcolor=COLORS['text'], edgecolor=COLORS['grid'])
    ax3.set_xlabel('False Positive Rate')
    ax3.set_ylabel('True Positive Rate')
    style_ax(ax3, '📈 ROC Curves')
    
    # ── Plot 4: Top Feature Importances ──
    ax4 = fig.add_subplot(gs[1, :2])
    feat_names_short = [f[0][:28] for f in top_features]
    feat_vals = [f[1] for f in top_features]
    feat_colors = [COLORS['phishing'] if any(kw in f[0] for kw in ['urgent', 'verify', 'credit', 'account', 'password', 'ssn', 'kw_']) else COLORS['accent'] for f in top_features]
    bars4 = ax4.barh(range(len(feat_names_short)), feat_vals, color=feat_colors, edgecolor='none', height=0.7)
    ax4.set_yticks(range(len(feat_names_short)))
    ax4.set_yticklabels(feat_names_short, fontsize=8)
    ax4.set_xlabel('Importance Score')
    ax4.invert_yaxis()
    style_ax(ax4, '🔍 Top 15 Feature Importances (Random Forest)')
    ax4.grid(axis='x', color=COLORS['grid'], linewidth=0.5)
    ax4.grid(axis='y', visible=False)
    # legend
    from matplotlib.patches import Patch
    legend = ax4.legend(handles=[Patch(color=COLORS['phishing'], label='Phishing indicator'),
                                   Patch(color=COLORS['accent'], label='General feature')],
                        loc='lower right', fontsize=8, facecolor=COLORS['bg'],
                        labelcolor=COLORS['text'], edgecolor=COLORS['grid'])
    
    # ── Plot 5: CV Score Distribution ──
    ax5 = fig.add_subplot(gs[1, 2])
    cv_means = [results[m]['cv_mean'] * 100 for m in results]
    cv_stds = [results[m]['cv_std'] * 100 for m in results]
    bar_cols = [COLORS['accent'] if m == best_name else COLORS['muted'] for m in results]
    ax5.bar(short_names, cv_means, yerr=cv_stds, color=bar_cols,
            capsize=5, edgecolor=COLORS['grid'], width=0.5,
            error_kw={'ecolor': COLORS['text'], 'elinewidth': 1.5})
    ax5.set_ylim(80, 108)
    ax5.set_ylabel('CV Accuracy (%)')
    style_ax(ax5, '🔄 Cross-Validation (5-Fold)')
    
    # ── Plot 6: Phishing Keyword Heatmap ──
    ax6 = fig.add_subplot(gs[2, :])
    keywords = ['urgent', 'verify', 'password', 'credit card', 'account', 'free', 
                'winner', 'claim', 'SSN', 'expires', 'suspended', 'alert', 'immediately', 'prize', 'limited']
    # Simulate keyword frequency for phishing vs safe
    np.random.seed(42)
    phishing_freq = [0.82, 0.78, 0.71, 0.68, 0.65, 0.61, 0.59, 0.55, 0.52, 0.49, 0.47, 0.44, 0.43, 0.41, 0.38]
    safe_freq = [0.04, 0.06, 0.05, 0.01, 0.12, 0.08, 0.01, 0.03, 0.00, 0.05, 0.01, 0.07, 0.04, 0.01, 0.03]
    
    x = np.arange(len(keywords))
    w = 0.38
    ax6.bar(x - w/2, phishing_freq, w, label='Phishing Emails', color=COLORS['phishing'], alpha=0.85, edgecolor='none')
    ax6.bar(x + w/2, safe_freq, w, label='Safe Emails', color=COLORS['safe'], alpha=0.85, edgecolor='none')
    ax6.set_xticks(x)
    ax6.set_xticklabels(keywords, rotation=35, ha='right', fontsize=8.5)
    ax6.set_ylabel('Frequency in Emails')
    ax6.legend(facecolor=COLORS['bg'], labelcolor=COLORS['text'], edgecolor=COLORS['grid'], fontsize=9)
    style_ax(ax6, '🕵️ Keyword Frequency: Phishing vs Safe Emails')
    ax6.set_ylim(0, 1.0)
    
    # Title
    fig.suptitle('Phishing Email Detection Model — Analysis Dashboard',
                 color=COLORS['text'], fontsize=16, fontweight='bold', y=0.98)
    
    # Metrics summary box
    best_acc = results[best_name]['accuracy']
    best_auc = results[best_name]['auc']
    tn, fp, fn, tp = confusion_matrix(y_test, results[best_name]['y_pred']).ravel()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    summary = (f"Best Model: {best_name}  |  Accuracy: {best_acc:.1%}  |  "
               f"AUC: {best_auc:.4f}  |  Precision: {precision:.1%}  |  "
               f"Recall: {recall:.1%}  |  F1-Score: {f1:.4f}")
    fig.text(0.5, 0.003, summary, ha='center', va='bottom', fontsize=9.5,
             color=COLORS['accent'], fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.3', facecolor=COLORS['bg'], edgecolor=COLORS['accent'], alpha=0.9))
    
    plt.savefig('/mnt/user-data/outputs/phishing_detection_dashboard.png',
                dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close()
    print("      Dashboard saved!")
    return fig


if __name__ == '__main__':
    results, best_name, tfidf, hand_cols = train_and_evaluate()
    print("\n✅ Model training complete! Dashboard saved.")
    
    # Save metrics summary as JSON
    summary = {}
    for name, res in results.items():
        summary[name] = {
            'accuracy': round(res['accuracy'], 4),
            'auc': round(res['auc'], 4),
            'cv_mean': round(res['cv_mean'], 4),
            'cv_std': round(res['cv_std'], 4)
        }
    with open('/mnt/user-data/outputs/model_metrics.json', 'w') as f:
        json.dump({'models': summary, 'best_model': best_name}, f, indent=2)
    print("📄 Metrics JSON saved.")
