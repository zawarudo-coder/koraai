import os
import io
import time
import uuid
import pandas as pd
import gc

# Désactivation de la télémétrie
os.environ["OTEL_SDK_DISABLED"] = "true"
os.environ["CREWAI_TELEMETRY_OPT_OUT"] = "true"

# =================================================================
# ⚙️ CONFIGURATION GÉNÉRATION (FORMAT DETECTION AI/HUMAN)
# =================================================================
CONFIG = {
    # UTILISATION DE 'r' devant les guillemets pour éviter les erreurs de chemin Windows
    # Dans ton CONFIG au début du script :
"file_source": "samples/stress/ai_human_detection_v1.csv", 
    "nb_to_generate": 5,
    "output_file": "CL_DATA_GOLD.csv",
    "model_name": "ollama/llama3.2:latest",
    "ollama_url": "http://127.0.0.1:11434"
}

# AI Agent setup deferred to generate_synthetic_data for faster script load

# --- 2. LOGIQUE DE GÉNÉRATION ---

def generate_synthetic_data(sample_context, n_rows):
    from crewai import Agent, Task, Crew, Process, LLM
    
    my_local_llm = LLM(
        model=CONFIG["model_name"], 
        base_url=CONFIG["ollama_url"], 
        temperature=0.8
    )
    
    cloner = Agent(
        role='Data Scientist spécialisé en NLP',
        goal='Générer des exemples réalistes de textes écrits par des humains ou des IA.',
        backstory="""Tu es un expert en analyse de texte. Tu génères des lignes CSV 
        qui imitent parfaitement la structure source. Tu respectes les colonnes : 
        id, text, human_or_ai, source_model, prompt, domain, language, edit_level, word_count, generation_date, version.
        SORTIE : CSV BRUT UNIQUEMENT. Pas de bla-bla.""",
        llm=my_local_llm,
        allow_delegation=False
    )

    t1 = Task(
        description=f"""Basé sur ce modèle de 3 lignes :\n{sample_context}
        
        ACTION : Génère exactement {n_rows} nouvelles lignes CSV.
        RÈGLES STRICTES :
        - 'id' : génère un UUID différent pour chaque ligne.
        - 'text' : crée des paragraphes de 2-3 phrases sur la tech, l'art ou la science.
        - 'human_or_ai' : 50% 'human', 50% 'ai'.
        - 'language' : varie entre 'fr', 'en', 'es'.
        - 'word_count' : calcule approximativement le nombre de mots du texte généré.
        - PAS d'entêtes. Format CSV pur.""",
        expected_output="Contenu CSV brut sans entêtes.",
        agent=cloner
    )

    crew = Crew(agents=[cloner], tasks=[t1], process=Process.sequential)
    return crew.kickoff().raw

# --- 3. EXÉCUTION ---

def run_factory():
    if not os.path.exists(CONFIG["file_source"]):
        print(f"❌ Fichier source introuvable : {CONFIG['file_source']}")
        return

    # Chargement pour récupérer les colonnes
    df_source = pd.read_csv(CONFIG["file_source"])
    columns = df_source.columns.tolist()
    # On donne un exemple propre à l'IA
    sample_context = df_source.head(3).to_csv(index=False)
    
    print(f"🏭 HADES Factory : Génération de {CONFIG['nb_to_generate']} spécimens...")
    
    try:
        raw_output = generate_synthetic_data(sample_context, CONFIG["nb_to_generate"])
        
        # Nettoyage Markdown
        clean_csv = str(raw_output).strip()
        if "```" in clean_csv:
            clean_csv = clean_csv.split("```")[1].replace("csv", "").strip()
        
        # Lecture du résultat
        new_data = pd.read_csv(io.StringIO(clean_csv), names=columns, header=None, on_bad_lines='skip')
        
        # Sécurité : Si l'IA a foiré les UUID, on les répare
        if new_data['id'].duplicated().any() or new_data['id'].isnull().any():
            new_data['id'] = [str(uuid.uuid4()) for _ in range(len(new_data))]

        # Sauvegarde
        new_data.to_csv(CONFIG["output_file"], index=False)
        
        print(f"\n✅ Succès ! Fichier sauvegardé : {CONFIG['output_file']}")
        print(new_data[['human_or_ai', 'language', 'word_count']].head())

        # Reset mémoire GPU
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    except Exception as e:
        print(f"⚠️ Erreur lors de la production : {e}")

if __name__ == "__main__":
    run_factory()