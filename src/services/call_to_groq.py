from groq import Groq
import os
from dotenv import load_dotenv

load_dotenv()


client = Groq(
    api_key=os.getenv("GROQ_API_KEY"),
)


def call_groq(content):
    # chat_completion = client.chat.completions.create(
    #     messages=[
    #         {
    #             "role": "system",
    #             "content": "You are an inference generating system. Your job is to generate inference from the given user input which is a combination of user prompt and context from rag db",
    #         },
    #         {
    #             "role": "user",
    #             "content": content,
    #         },
    #     ],
    #     # model="llama-3.3-70b-versatile",
    #     model="groq/compound",
    #     stream=True,
    # )

    stream = client.chat.completions.create(
        messages=[
            {
                "role": "system",
                "content": "You are an inference generating system. Your job is to generate inference from the given user input which is a combination of user prompt and context from rag db",
            },
            # Set a user message for the assistant to respond to.
            {
                "role": "user",
                "content": content,
            },
        ],
        # The language model which will generate the completion.
        model="groq/compound",
        # model="openai/gpt-oss-20b",
        # model="llama-3.3-70b-versatile",
        # Optional parameters
        #
        # Controls randomness: lowering results in less random completions.
        # As the temperature approaches zero, the model will become deterministic
        # and repetitive.
        # temperature=0.5,
        # The maximum number of tokens to generate. Requests can use up to
        # 2048 tokens shared between prompt and completion.
        # max_completion_tokens=1024,
        # Controls diversity via nucleus sampling: 0.5 means half of all
        # likelihood-weighted options are considered.
        # top_p=1,
        # A stop sequence is a predefined or user-specified text string that
        # signals an AI to stop generating content, ensuring its responses
        # remain focused and concise. Examples include punctuation marks and
        # markers like "[end]".
        # stop=None,
        # If set, partial message deltas will be sent.
        stream=True,
        # reasoning_format="hidden",
    )

    # Print the incremental deltas returned by the LLM.
    message = ""
    for chunk in stream:
        content = chunk.choices[0].delta.content
        if content is not None:
            message += content

    # print(message)
    return message


# For testing
# call_groq(prompt)
