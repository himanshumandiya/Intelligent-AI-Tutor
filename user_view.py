class QueryProcessor:

    def process_query(self, query, level):

        level = level.lower().strip()

        if level not in ["beginner", "intermediate", "expert"]:

            level = "beginner"

        return {
            "query": query,
            "level": level
        }
