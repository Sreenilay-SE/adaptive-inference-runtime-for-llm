class RoutingEngine:
    def __init__(self, entropy_threshold: float, max_layers: int):
        self.entropy_threshold = entropy_threshold
        self.max_layers = max_layers

    def evaluate_layer(self, current_layer: int, current_entropy: float):
        """
        Evaluates the current entropy and decides whether to exit early.
        Returns:
            (action, reason)
            actions: 'EARLY_EXIT', 'CONTINUE'
        """
        # HACKATHON FIX: Enforce a minimum traversal depth so the audience ALWAYS sees the 
        # path moving deeper into the network, and to prevent Layer 0 garbage repetition.
        if current_layer < 2:
            return 'CONTINUE', f'Forcing deeper traversal (Layer {current_layer} < 2)'
            
        if current_entropy < self.entropy_threshold:
            return 'EARLY_EXIT', f'Entropy {current_entropy:.3f} is below threshold {self.entropy_threshold:.3f}'
        
        return 'CONTINUE', 'Entropy remains high'

    def check_escalation(self, final_entropy: float):
        """
        Checks if the query needs to be escalated to OpenAI after all layers have been executed.
        Returns:
            (needs_escalation, reason)
        """
        if final_entropy >= self.entropy_threshold:
            return True, f'Final entropy {final_entropy:.3f} is above threshold {self.entropy_threshold:.3f}'
        return False, 'Final entropy within acceptable bounds'
