from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.llm import LLMChain
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_core.documents import Document

llm = ChatOllama(
    model = "mistral-small3.1",
    # base_url="http://140.115.59.61:11434/"
)

from langchain_core.prompts import ChatPromptTemplate

from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are an expert meeting summarizer.
Your task is to read the meeting transcript and return a well-structured summary in the target language: {language}.

Respond in the following structure:
1. **Summary**: A concise paragraph summarizing the meeting’s purpose and outcome.
2. **Key Discussion Points**: Bullet points of the main topics discussed.
3. **Action Items**: Bullet points of tasks to be completed, including responsible persons and deadlines (if available).

Transcript:
{context}
"""
    )
])


# Instantiate chain
chain = create_stuff_documents_chain(llm, prompt)
# transcript = """
# 前三個格子都是相對比較大的那這前三個格子一定是最大次大相對小剩下的就是輝輝的一半格可是他可能會有選取狀態例如他被選的時候他就會變大他就像設計有動畫效果的理論上會不打緊我至少也是但是第一眼看下去在沒被選取的時候的狀態就是那種自然的有最大次大相對小的一半 那某個被點到之後他如果要被highlight那是他們的創意嘛那我就沒意見好所以然後我希望在沒有點選的時候其實就有我上次說的推薦文字那些什麼閃光效果他們就寫在這邊選什麼就是寫在這邊什麼宣音會有什麼大 大什麼的但是隨便寫了一個字嘛對不對對對對他說稍之後會寫在這邊文字好那所以不對啊全言佩佩也寫錯了這是亂寫的就表示說文字會寫在這裡 好所以它的意思其實因為比如說像這個就是顯示一個信用卡信用卡就是一般的嘛對不對對好然後像這一個就是line tag對口才有夠活的到底是什麼東西但這個文字也不重要它就是一個 那個文字會反應這邊的意思不太對的原因是因為logo是一個東西一個元素另外一個元素其實是它本來的正式這個字符的中文的名稱okay然後第三個元素其實就是那個可以被我們在後臺填寫我們要highlight它什麼比如說比如說幾月幾號我假設如果這個功能 可以讓我寫選定幾月幾號到幾月幾號然後要show什麼文字然後我就按發佈同時你這功能也可以讓我選第一名是誰第二名是誰第三名是誰第四名是誰就讓我可以調整所以如果我的想像沒有錯的話當我選擇了這一些這個順位之後那只有前三名會讓我有機會可以針對他的那個推薦文字去寫些什麼 嗯那我當然就一定會寫說這個推薦您擊退大戰怎麼覺得這個這個支付可以給你有五趴回饋十趴回饋三十趴回饋或是加徵多少的點數什麼的嗯那他在什麼都沒點的時候就可以看到前三名的都這麼厲害這樣這樣就很牛了 那他如果願意點進去那要再看到些什麼那頂多就是可能第二層可以讓我寫更細的東西那如果沒有要準備讓我做第二層要更細的東西可以讓我希望第一第一行就有很簡單的一個字可以去呈現這個字符我們真的很推薦他因為他有什麼奇葩的回饋這樣子那可能就會是這邊中文名字然後下面是文字 對那就會有那可能一般的就不會有文字了對一般的就只會有它的中文名字中文名字不會有個推薦文字好所以總歸要四種大小嘛對然後那個推薦文字的部分可以讓我用不同的顏色的話會更好 比較highlight可能比較不適合因為技術上可以但是你會很難調配前臺的這個背景哪個文字顏色是明顯的好對那就純粹就看那個文字寫的有多吸引人這樣子對好可以 那大中小閣三個可以嘛對不對可以那總共會有四個大小對對對那這邊就這樣就好了好然後在他本來已經有的這一邊對如果比如他本來選了來背那來背這段期間有活動就是我剛這個推薦文字apply的時候理論上這邊的來背也要能夠看到那個文字 嗯那他當他進來看到他可能一時衝動想要去換那個對我們比較不利的或是對他來說相對不利的那個支付可是他本來綁定或本來已經正在用的那個支付工具剛好有活動那他可以不要換嗯對因為他不換對我們跟對他都有利嗯好 那所以我會建議這邊有什麼推薦文字在這邊就要能夠跟著秀出來如果他是那個前三名被推薦的那個支付工具好ok然後剩下的下面這一邊就是其他的比如說他綁了三個那我們未來有八個這邊下面會有五個嘛那五個好像就跟這邊一樣是列表選的就可以了 嗯然後是要被推薦的一樣就會比較大眾向這樣子如果推薦就一定扳回這樣子扳給領錢ok好大家沒有問題就沒有其他的建議好那我再跟他們講好謝謝感謝感謝 因為之前他們要求的所以他們其實是可以的只是之前太忙都沒有來畫這些就是之前的情況下他們畫的直接進開發那因為幾次的scrum會議就是我這邊看到都會直接說我要怎麼樣怎麼樣好他們後來就是會先畫給我去直接進開發太棒了終於專業感謝謝 八三四五三二五六七八 同學如果有需要排定飯糰可以通常是拿幾餐有名餐就拿幾餐我只要必要一碗只有味道第一碗就這兩餐很極大的窮人

# """
# docs = [Document(page_content=transcript)]
