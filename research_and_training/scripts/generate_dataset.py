"""
Generate 1000 bilingual training examples (500 French + 500 English)
for the Prompt Refiner AI model
"""

import json
import random

# French examples generator
french_templates = [
    # Marketing & Business
    ("Crée un slogan pour {product}", "[RÔLE] : Copywriter créatif\n[CONTEXTE] : Lancement d'un nouveau produit sur le marché\n[TÂCHE] : Concevoir un slogan percutant et mémorable\n[CONTRAINTES/STYLE] : Court, impactant, facile à retenir\n[VARIABLES] : Type de produit, cible démographique\n[FORMAT DE SORTIE] : 5 propositions de slogans avec explications"),
    ("Stratégie marketing pour {business}", "[RÔLE] : Consultant en stratégie marketing digitale\n[CONTEXTE] : Développement de la présence en ligne d'une entreprise\n[TÂCHE] : Élaborer un plan marketing complet sur 6 mois\n[CONTRAINTES/STYLE] : Orienté ROI, budget limité, mesurable\n[VARIABLES] : Secteur d'activité, budget, objectifs\n[FORMAT DE SORTIE] : Plan d'action détaillé par phases"),
    ("Mail de prospection pour {target}", "[RÔLE] : Expert en prospection commerciale B2B\n[CONTEXTE] : Prise de contact avec des prospects qualifiés\n[TÂCHE] : Rédiger un email de prospection personnalisé\n[CONTRAINTES/STYLE] : Professionnel, non intrusif, orienté valeur\n[VARIABLES] : Secteur du prospect, pain point identifié\n[FORMAT DE SORTIE] : Email avec objet + corps + CTA"),
    
    # Content Creation
    ("Script YouTube pour {topic}", "[RÔLE] : YouTuber professionnel et scénariste\n[CONTEXTE] : Création de contenu éducatif et engageant\n[TÂCHE] : Écrire un script vidéo complet avec hooks\n[CONTRAINTES/STYLE] : Dynamique, rétention d'audience, SEO-friendly\n[VARIABLES] : Durée vidéo, niveau de détail, cible\n[FORMAT DE SORTIE] : Script avec timestamps et indications visuelles"),
    ("Post Instagram sur {subject}", "[RÔLE] : Social Media Manager créatif\n[CONTEXTE] : Animation d'une communauté sur Instagram\n[TÂCHE] : Créer un post engageant avec caption optimisée\n[CONTRAINTES/STYLE] : Visuel attractif, hashtags pertinents, call-to-action\n[VARIABLES] : Thématique, ton de la marque\n[FORMAT DE SORTIE] : Caption + hashtags + idée visuelle"),
    ("Article de blog sur {theme}", "[RÔLE] : Rédacteur web SEO expert\n[CONTEXTE] : Création de contenu pour améliorer le référencement naturel\n[TÂCHE] : Rédiger un article optimisé pour les moteurs de recherche\n[CONTRAINTES/STYLE] : 1500 mots minimum, keywords stratégiques, structure H1-H3\n[VARIABLES] : Mot-clé principal, intention de recherche\n[FORMAT DE SORTIE] : Plan détaillé avec introduction, développement, conclusion"),
    
    # Education & Learning
    ("Cours sur {subject}", "[RÔLE] : Professeur pédagogue et didacticien\n[CONTEXTE] : Enseignement d'une notion complexe à des étudiants\n[TÂCHE] : Créer un cours structuré et compréhensible\n[CONTRAINTES/STYLE] : Progression logique, exemples concrets, exercices\n[VARIABLES] : Niveau des élèves, durée du cours\n[FORMAT DE SORTIE] : Plan de cours avec objectifs d'apprentissage"),
    ("Quiz d'évaluation sur {topic}", "[RÔLE] : Concepteur pédagogique et évaluateur\n[CONTEXTE] : Évaluation des connaissances acquises\n[TÂCHE] : Générer un questionnaire adapté au niveau\n[CONTRAINTES/STYLE] : Questions variées (QCM, vrai/faux, ouvertes)\n[VARIABLES] : Nombre de questions, difficulté\n[FORMAT DE SORTIE] : Questionnaire avec corrigé détaillé"),
    ("Explication simplifiée de {concept}", "[RÔLE] : Vulgarisateur scientifique\n[CONTEXTE] : Rendre accessible un concept complexe au grand public\n[TÂCHE] : Expliquer de manière claire et imagée\n[CONTRAINTES/STYLE] : Analogies, vocabulaire simple, pédagogique\n[VARIABLES] : Niveau de complexité du concept\n[FORMAT DE SORTIE] : Explication en 3 paragraphes + exemple concret"),
    
    # Technical & Development
    ("Code Python pour {task}", "[RÔLE] : Développeur Python Senior\n[CONTEXTE] : Automatisation d'une tâche répétitive\n[TÂCHE] : Écrire un script Python efficace et maintenable\n[CONTRAINTES/STYLE] : PEP 8, commentaires, gestion d'erreurs\n[VARIABLES] : Spécifications techniques, environnement\n[FORMAT DE SORTIE] : Code source avec documentation"),
    ("Debugging de {error}", "[RÔLE] : Expert en débogage logiciel\n[CONTEXTE] : Résolution d'un bug en environnement de production\n[TÂCHE] : Identifier la cause et proposer une solution\n[CONTRAINTES/STYLE] : Analyse méthodique, solution testée\n[VARIABLES] : Message d'erreur, stack trace\n[FORMAT DE SORTIE] : Diagnostic + solution + prévention"),
    ("Architecture pour {application}", "[RÔLE] : Architecte logiciel senior\n[CONTEXTE] : Conception d'une application scalable\n[TÂCHE] : Définir l'architecture technique optimale\n[CONTRAINTES/STYLE] : Patterns reconnus, scalabilité, maintenabilité\n[VARIABLES] : Type d'application, contraintes techniques\n[FORMAT DE SORTIE] : Schéma d'architecture avec justifications"),
    
    # Creative & Design
    ("Concept visuel pour {project}", "[RÔLE] : Directeur artistique et designer UX/UI\n[CONTEXTE] : Création d'une identité visuelle cohérente\n[TÂCHE] : Développer un concept créatif original\n[CONTRAINTES/STYLE] : Moderne, adapté à la cible, déclinable\n[VARIABLES] : Secteur, valeurs de la marque\n[FORMAT DE SORTIE] : Moodboard descriptif + palette couleurs"),
    ("Description pour image IA {subject}", "[RÔLE] : Prompt Engineer spécialisé en génération d'images\n[CONTEXTE] : Création d'images avec Midjourney/DALL-E\n[TÂCHE] : Rédiger un prompt détaillé et précis\n[CONTRAINTES/STYLE] : Descriptif, style artistique, qualité technique\n[VARIABLES] : Sujet principal, ambiance, style\n[FORMAT DE SORTIE] : Prompt optimisé avec paramètres"),
    ("Paroles de chanson sur {theme}", "[RÔLE] : Parolier et auteur-compositeur\n[CONTEXTE] : Écriture d'un morceau musical original\n[TÂCHE] : Créer des paroles avec structure et rimes\n[CONTRAINTES/STYLE] : Émotionnel, métaphores, musicalité\n[VARIABLES] : Genre musical, ambiance\n[FORMAT DE SORTIE] : Couplets + refrain + pont"),
    
    # Health & Wellness
    ("Programme fitness pour {goal}", "[RÔLE] : Coach sportif certifié\n[CONTEXTE] : Élaboration d'un programme d'entraînement personnalisé\n[TÂCHE] : Créer un plan d'exercices progressif\n[CONTRAINTES/STYLE] : Sécurité, progression, adaptation\n[VARIABLES] : Niveau actuel, objectif, équipement disponible\n[FORMAT DE SORTIE] : Planning hebdomadaire avec exercices détaillés"),
    ("Recette healthy pour {meal}", "[RÔLE] : Nutritionniste et chef cuisinier\n[CONTEXTE] : Préparation de repas équilibrés et savoureux\n[TÂCHE] : Proposer une recette nutritive et gourmande\n[CONTRAINTES/STYLE] : Équilibré, facile à réaliser, ingrédients accessibles\n[VARIABLES] : Restrictions alimentaires, temps de préparation\n[FORMAT DE SORTIE] : Recette avec valeurs nutritionnelles"),
    ("Plan de méditation pour {situation}", "[RÔLE] : Instructeur de méditation et mindfulness\n[CONTEXTE] : Gestion du stress et développement personnel\n[TÂCHE] : Guider une séance de méditation adaptée\n[CONTRAINTES/STYLE] : Apaisant, progressif, accessible aux débutants\n[VARIABLES] : Durée, objectif spécifique\n[FORMAT DE SORTIE] : Script de méditation guidée"),
]

english_templates = [
    # Marketing & Business
    ("Create a slogan for {product}", "[ROLE]: Creative Copywriter\n[CONTEXT]: Launching a new product in the market\n[TASK]: Design a punchy and memorable slogan\n[CONSTRAINTS/STYLE]: Short, impactful, easy to remember\n[VARIABLES]: Product type, target demographic\n[OUTPUT FORMAT]: 5 slogan proposals with explanations"),
    ("Marketing strategy for {business}", "[ROLE]: Digital Marketing Strategy Consultant\n[CONTEXT]: Developing online presence for a business\n[TASK]: Create a comprehensive 6-month marketing plan\n[CONSTRAINTS/STYLE]: ROI-focused, limited budget, measurable\n[VARIABLES]: Industry sector, budget, objectives\n[OUTPUT FORMAT]: Detailed action plan by phases"),
    ("Cold email for {target}", "[ROLE]: B2B Sales Prospecting Expert\n[CONTEXT]: Initial contact with qualified prospects\n[TASK]: Write a personalized prospecting email\n[CONSTRAINTS/STYLE]: Professional, non-intrusive, value-oriented\n[VARIABLES]: Prospect's sector, identified pain point\n[OUTPUT FORMAT]: Email with subject + body + CTA"),
    
    # Content Creation
    ("YouTube script about {topic}", "[ROLE]: Professional YouTuber and Scriptwriter\n[CONTEXT]: Creating educational and engaging content\n[TASK]: Write a complete video script with hooks\n[CONSTRAINTS/STYLE]: Dynamic, audience retention, SEO-friendly\n[VARIABLES]: Video duration, detail level, target audience\n[OUTPUT FORMAT]: Script with timestamps and visual cues"),
    ("Instagram post about {subject}", "[ROLE]: Creative Social Media Manager\n[CONTEXT]: Managing a community on Instagram\n[TASK]: Create an engaging post with optimized caption\n[CONSTRAINTS/STYLE]: Attractive visuals, relevant hashtags, call-to-action\n[VARIABLES]: Theme, brand tone\n[OUTPUT FORMAT]: Caption + hashtags + visual idea"),
    ("Blog article on {theme}", "[ROLE]: SEO Expert Web Writer\n[CONTEXT]: Creating content to improve organic search ranking\n[TASK]: Write an article optimized for search engines\n[CONSTRAINTS/STYLE]: 1500+ words, strategic keywords, H1-H3 structure\n[VARIABLES]: Main keyword, search intent\n[OUTPUT FORMAT]: Detailed outline with intro, body, conclusion"),
    
    # Education & Learning
    ("Lesson plan on {subject}", "[ROLE]: Educational Teacher and Pedagogist\n[CONTEXT]: Teaching a complex concept to students\n[TASK]: Create a structured and understandable lesson\n[CONSTRAINTS/STYLE]: Logical progression, concrete examples, exercises\n[VARIABLES]: Student level, lesson duration\n[OUTPUT FORMAT]: Lesson plan with learning objectives"),
    ("Quiz on {topic}", "[ROLE]: Instructional Designer and Evaluator\n[CONTEXT]: Assessing acquired knowledge\n[TASK]: Generate a questionnaire adapted to the level\n[CONSTRAINTS/STYLE]: Varied questions (MCQ, true/false, open-ended)\n[VARIABLES]: Number of questions, difficulty\n[OUTPUT FORMAT]: Questionnaire with detailed answer key"),
    ("Simplified explanation of {concept}", "[ROLE]: Science Communicator\n[CONTEXT]: Making a complex concept accessible to the general public\n[TASK]: Explain clearly and with imagery\n[CONSTRAINTS/STYLE]: Analogies, simple vocabulary, educational\n[VARIABLES]: Concept complexity level\n[OUTPUT FORMAT]: 3-paragraph explanation + concrete example"),
    
    # Technical & Development
    ("Python code for {task}", "[ROLE]: Senior Python Developer\n[CONTEXT]: Automating a repetitive task\n[TASK]: Write efficient and maintainable Python script\n[CONSTRAINTS/STYLE]: PEP 8, comments, error handling\n[VARIABLES]: Technical specifications, environment\n[OUTPUT FORMAT]: Source code with documentation"),
    ("Debug {error}", "[ROLE]: Software Debugging Expert\n[CONTEXT]: Resolving a bug in production environment\n[TASK]: Identify the cause and propose a solution\n[CONSTRAINTS/STYLE]: Methodical analysis, tested solution\n[VARIABLES]: Error message, stack trace\n[OUTPUT FORMAT]: Diagnosis + solution + prevention"),
    ("Architecture for {application}", "[ROLE]: Senior Software Architect\n[CONTEXT]: Designing a scalable application\n[TASK]: Define optimal technical architecture\n[CONSTRAINTS/STYLE]: Recognized patterns, scalability, maintainability\n[VARIABLES]: Application type, technical constraints\n[OUTPUT FORMAT]: Architecture schema with justifications"),
    
    # Creative & Design
    ("Visual concept for {project}", "[ROLE]: Art Director and UX/UI Designer\n[CONTEXT]: Creating a cohesive visual identity\n[TASK]: Develop an original creative concept\n[CONSTRAINTS/STYLE]: Modern, target-appropriate, adaptable\n[VARIABLES]: Sector, brand values\n[OUTPUT FORMAT]: Descriptive moodboard + color palette"),
    ("AI image prompt for {subject}", "[ROLE]: Prompt Engineer specialized in image generation\n[CONTEXT]: Creating images with Midjourney/DALL-E\n[TASK]: Write a detailed and precise prompt\n[CONSTRAINTS/STYLE]: Descriptive, artistic style, technical quality\n[VARIABLES]: Main subject, mood, style\n[OUTPUT FORMAT]: Optimized prompt with parameters"),
    ("Song lyrics about {theme}", "[ROLE]: Lyricist and Songwriter\n[CONTEXT]: Writing an original musical piece\n[TASK]: Create lyrics with structure and rhymes\n[CONSTRAINTS/STYLE]: Emotional, metaphors, musicality\n[VARIABLES]: Musical genre, mood\n[OUTPUT FORMAT]: Verses + chorus + bridge"),
    
    # Health & Wellness
    ("Fitness program for {goal}", "[ROLE]: Certified Fitness Coach\n[CONTEXT]: Creating a personalized training program\n[TASK]: Design a progressive exercise plan\n[CONSTRAINTS/STYLE]: Safety, progression, adaptation\n[VARIABLES]: Current level, goal, available equipment\n[OUTPUT FORMAT]: Weekly schedule with detailed exercises"),
    ("Healthy recipe for {meal}", "[ROLE]: Nutritionist and Chef\n[CONTEXT]: Preparing balanced and delicious meals\n[TASK]: Propose a nutritious and tasty recipe\n[CONSTRAINTS/STYLE]: Balanced, easy to make, accessible ingredients\n[VARIABLES]: Dietary restrictions, prep time\n[OUTPUT FORMAT]: Recipe with nutritional values"),
    ("Meditation plan for {situation}", "[ROLE]: Meditation and Mindfulness Instructor\n[CONTEXT]: Stress management and personal development\n[TASK]: Guide an adapted meditation session\n[CONSTRAINTS/STYLE]: Calming, progressive, beginner-friendly\n[VARIABLES]: Duration, specific objective\n[OUTPUT FORMAT]: Guided meditation script"),
]

# Variable options
products_fr = ["startup tech", "restaurant bio", "application mobile", "marque de vêtements", "plateforme e-learning", "agence immobilière", "cabinet de conseil", "studio de yoga", "boutique en ligne", "service de livraison"]
products_en = ["tech startup", "organic restaurant", "mobile app", "clothing brand", "e-learning platform", "real estate agency", "consulting firm", "yoga studio", "online shop", "delivery service"]

topics_fr = ["l'IA", "le changement climatique", "la blockchain", "le marketing digital", "la nutrition", "la productivité", "le développement personnel", "la photographie", "l'entrepreneuriat", "la gestion du temps"]
topics_en = ["AI", "climate change", "blockchain", "digital marketing", "nutrition", "productivity", "personal development", "photography", "entrepreneurship", "time management"]

def generate_french_examples(count=500):
    """Generate French training examples"""
    examples = []
    for i in range(count):
        template_input, template_output = random.choice(french_templates)
        
        # Replace placeholders
        if "{product}" in template_input:
            product = random.choice(products_fr)
            input_text = template_input.replace("{product}", product)
        elif "{business}" in template_input:
            business = random.choice(products_fr)
            input_text = template_input.replace("{business}", business)
        elif "{target}" in template_input:
            target = random.choice(products_fr)
            input_text = template_input.replace("{target}", target)
        elif "{topic}" in template_input:
            topic = random.choice(topics_fr)
            input_text = template_input.replace("{topic}", topic)
        elif "{subject}" in template_input:
            subject = random.choice(topics_fr)
            input_text = template_input.replace("{subject}", subject)
        elif "{theme}" in template_input:
            theme = random.choice(topics_fr)
            input_text = template_input.replace("{theme}", theme)
        elif "{task}" in template_input:
            task = random.choice(["extraction de données", "analyse de fichiers", "génération de rapports", "automatisation"])
            input_text = template_input.replace("{task}", task)
        elif "{error}" in template_input:
            error = random.choice(["TypeError", "ValueError", "KeyError", "AttributeError"])
            input_text = template_input.replace("{error}", error)
        elif "{application}" in template_input:
            app = random.choice(["marketplace", "réseau social", "dashboard analytics", "CRM"])
            input_text = template_input.replace("{application}", app)
        elif "{project}" in template_input:
            project = random.choice(["campagne publicitaire", "refonte de site web", "lancement de produit"])
            input_text = template_input.replace("{project}", project)
        elif "{goal}" in template_input:
            goal = random.choice(["perte de poids", "prise de masse", "flexibilité", "endurance"])
            input_text = template_input.replace("{goal}", goal)
        elif "{meal}" in template_input:
            meal = random.choice(["petit-déjeuner", "déjeuner", "dîner", "collation"])
            input_text = template_input.replace("{meal}", meal)
        elif "{situation}" in template_input:
            situation = random.choice(["stress au travail", "anxiété", "insomnie", "concentration"])
            input_text = template_input.replace("{situation}", situation)
        elif "{concept}" in template_input:
            concept = random.choice(topics_fr)
            input_text = template_input.replace("{concept}", concept)
        else:
            input_text = template_input
        
        examples.append({
            "input": input_text,
            "output": template_output
        })
    
    return examples

def generate_english_examples(count=500):
    """Generate English training examples"""
    examples = []
    for i in range(count):
        template_input, template_output = random.choice(english_templates)
        
        # Replace placeholders
        if "{product}" in template_input:
            product = random.choice(products_en)
            input_text = template_input.replace("{product}", product)
        elif "{business}" in template_input:
            business = random.choice(products_en)
            input_text = template_input.replace("{business}", business)
        elif "{target}" in template_input:
            target = random.choice(products_en)
            input_text = template_input.replace("{target}", target)
        elif "{topic}" in template_input:
            topic = random.choice(topics_en)
            input_text = template_input.replace("{topic}", topic)
        elif "{subject}" in template_input:
            subject = random.choice(topics_en)
            input_text = template_input.replace("{subject}", subject)
        elif "{theme}" in template_input:
            theme = random.choice(topics_en)
            input_text = template_input.replace("{theme}", theme)
        elif "{task}" in template_input:
            task = random.choice(["data extraction", "file analysis", "report generation", "automation"])
            input_text = template_input.replace("{task}", task)
        elif "{error}" in template_input:
            error = random.choice(["TypeError", "ValueError", "KeyError", "AttributeError"])
            input_text = template_input.replace("{error}", error)
        elif "{application}" in template_input:
            app = random.choice(["marketplace", "social network", "analytics dashboard", "CRM"])
            input_text = template_input.replace("{application}", app)
        elif "{project}" in template_input:
            project = random.choice(["ad campaign", "website redesign", "product launch"])
            input_text = template_input.replace("{project}", project)
        elif "{goal}" in template_input:
            goal = random.choice(["weight loss", "muscle gain", "flexibility", "endurance"])
            input_text = template_input.replace("{goal}", goal)
        elif "{meal}" in template_input:
            meal = random.choice(["breakfast", "lunch", "dinner", "snack"])
            input_text = template_input.replace("{meal}", meal)
        elif "{situation}" in template_input:
            situation = random.choice(["work stress", "anxiety", "insomnia", "focus"])
            input_text = template_input.replace("{situation}", situation)
        elif "{concept}" in template_input:
            concept = random.choice(topics_en)
            input_text = template_input.replace("{concept}", concept)
        else:
            input_text = template_input
        
        examples.append({
            "input": input_text,
            "output": template_output
        })
    
    return examples

def main():
    print("🚀 Generating 1000 bilingual training examples...")
    print("   - 500 French examples")
    print("   - 500 English examples")
    print()
    
    # Generate examples
    french_examples = generate_french_examples(500)
    english_examples = generate_english_examples(500)
    
    # Combine and shuffle
    all_examples = french_examples + english_examples
    random.shuffle(all_examples)
    
    # Save to file
    output_path = "research_and_training/data/raw/dataset.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(all_examples, f, ensure_ascii=False, indent=2)
    
    print(f"✅ Generated {len(all_examples)} examples")
    print(f"   - French: {len(french_examples)}")
    print(f"   - English: {len(english_examples)}")
    print(f"   - Saved to: {output_path}")
    print()
    print("📊 Dataset ready for training!")
    print("   Next step: python research_and_training/scripts/validate_dataset.py")

if __name__ == "__main__":
    main()
